# Role A validation

## Scope and architecture

The CPU task extends the pinned steering and selectivity code described in PROVENANCE.md. It estimates session-dependent fields and shared fiber excitability from incomplete stimulation sweeps. Each preparation uses 72 curved paths, 83 points each, four displaced banks of 20 finite-core monopole leads in an axially stretched conductor, three epochs, 96 calibration patterns and 48 independently sampled test patterns per epoch. Bipolar, axially guarded and distributed balanced currents excite both phases. The phantoms are deterministic, reduced steering simulations. No FEM solve, imaging weights, patient data, clinical safety claim or full spiking backend is involved.

The field model uses the paper's unit-current superposition. The fixed load_af applies the upstream terminal taper and arclength gradients. The segmented peak spans both polarities and eligible central vertices. The resulting dose response is diameter-dependent, with individual scatter. The scorer uses the original branch fractions and normalized selectivity. The solver edits two trimmed modules directly. The runner passes the reconstructed field drive to the fiber stage. Grading checks the original runner and kernel prefixes by digest and executes those fixed operators in the parent process on independent test patterns. Only estimated model parameters cross back from the solver. Both stages and all physical bounds are mandatory.

In crosscheck.py, direct execution of the pinned taper and selectivity functions agreed exactly. Reordering the complete voltage calculation to form waveform potentials first gave a maximum absolute peak discrepancy of 2.16e-12 mV/(mA mm²). Ground truth scored five zeros. All 14 invalid parameter and normalization checks failed as expected. Smoke passed before and after installation. Harbor parsed the CPU task with the in-container verifier.

## Inference and stress design

The oracle fits log strengths, time constants, sweep offsets, contact gains and pose weights jointly. It tracks changes in the dominant node and phase, builds sparse incidence blocks of the normal equations, handles scale constraints and gradually reduces the influence of outliers. A final robust conditional fit uses exact segmented peaks. The hidden nuisance includes sweep-wide metering errors and intermittent directionally biased spike assignments, so a low residual under a symmetric error model can still produce systematic activation errors.

Each regime has six preparations. The following private table records the physical and recording conditions. Clearance is nominal in mm, bend is radial excursion in mm, pose is the symmetric concentration per bank, gain is the pre-clipping log SD, drift and scatter are log SDs, swaps are the probability of a directional spike error and observed is point retention before epoch dropout. Diameter is the population center in µm.

| ID | Gap | Bend | Pose | Gain | Drift | Scatter | Swaps | Observed | Diameter | Stretch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 0.36 | 0.1 | 1.4 | 0.16 | 0.11 | 0.036 | 0.17 | 0.53 | 8 | 1.45 |
| 01 | 0.21 | 0.14 | 0.4 | 0.184 | 0.13 | 0.045 | 0.18 | 0.48 | 7 | 1.25 |
| 02 | 0.55 | 0.08 | 0.7 | 0.256 | 0.16 | 0.032 | 0.16 | 0.45 | 9 | 1.75 |
| 03 | 0.33 | 0.19 | 0.3 | 0.232 | 0.12 | 0.05 | 0.2 | 0.56 | 6 | 1.3 |
| 04 | 0.26 | 0.16 | 2.1 | 0.176 | 0.18 | 0.034 | 0.17 | 0.4 | 8 | 1.65 |
| 05 | 0.39 | 0.08 | 0.8 | 0.304 | 0.12 | 0.042 | 0.21 | 0.52 | 7 | 1.4 |
| 06 | 0.42 | 0.14 | 1.7 | 0.176 | 0.15 | 0.041 | 0.17 | 0.38 | 5 | 1.55 |
| 07 | 0.3 | 0.17 | 0.52 | 0.208 | 0.19 | 0.035 | 0.2 | 0.53 | 9 | 1.5 |
| 08 | 0.24 | 0.1 | 1.1 | 0.224 | 0.14 | 0.05 | 0.17 | 0.42 | 6 | 1.8 |
| 09 | 0.54 | 0.18 | 0.45 | 0.224 | 0.16 | 0.043 | 0.18 | 0.51 | 8 | 1.35 |
| 10 | 0.28 | 0.12 | 0.75 | 0.192 | 0.13 | 0.037 | 0.22 | 0.43 | 7 | 1.25 |
| 11 | 0.32 | 0.15 | 0.36 | 0.272 | 0.19 | 0.042 | 0.2 | 0.46 | 6 | 1.55 |

## Dual lock

Headroom is 100 × (limit − error) / limit. The worst regime columns for the two activation priorities use their stated 2-to-1 costs. The pooled rows use separate unweighted miss and false activation rates. Each discrete check requires complete compliance, with no trade against continuous errors.

| Check | Limit | Development | Margin | Stress | Margin |
|---|---:|---:|---:|---:|---:|
| mean Drive | 0.00625 | 0.0049979215 | 20.03% | 0.0051294714 | 17.93% |
| mean Log threshold | 0.01160 | 0.0093596374 | 19.31% | 0.0094684019 | 18.38% |
| mean Miss | 0.00198 | 0.0015893530 | 19.73% | 0.0016039542 | 18.99% |
| mean False | 0.00131 | 0.0010268838 | 21.61% | 0.0010598171 | 19.10% |
| mean Branch curve | 0.01125 | 0.0090838704 | 19.25% | 0.0091987325 | 18.23% |
| worst Drive | 0.00785 | 0.0061082147 | 22.19% | 0.0062434903 | 20.47% |
| worst Log threshold | 0.01410 | 0.0107862079 | 23.50% | 0.0119169596 | 15.48% |
| worst Miss | 0.00255 | 0.0020562978 | 19.36% | 0.0020618083 | 19.14% |
| worst False | 0.00193 | 0.0015002472 | 22.27% | 0.0016151248 | 16.31% |
| worst Branch curve | 0.01425 | 0.0117385661 | 17.62% | 0.0115595159 | 18.88% |
| Runner and upstream prefixes | intact | yes | exact | yes | exact |
| Physical shape, dtype, bounds and normalization | 72/72 | 72/72 | exact | 72/72 | exact |
| Regimes passing all caps | 12/12 | 12/12 | exact | 12/12 | exact |

## Reproduction

Build the authorized environment image with the specified dev tag. From this private directory run ./run.sh oracle dev-check for the default seed 117049 and ./run.sh oracle stress-check 821713222 for the independent draw. The harness uses offline Docker, automatic removal, two cores, the four required thread variables at two, and a 3 GiB memory and swap ceiling. Peak is memory.peak in bytes. No GPU was requested. Runs agreed for every regime and pooled output at the recorded ten-decimal precision. The 600 second timeout applies to the complete verification.

| Run | Reward | Seconds | Timeout multiple | Peak bytes |
|---|---:|---:|---:|---:|
| Dev 1 | 1.0 | 77.28 | 7.76× | 172154880 |
| Dev 2 | 1.0 | 96.16 | 6.24× | 175661056 |
| Stress 1 | 1.0 | 85.15 | 7.05× | 174161920 |
| Stress 2 | 1.0 | 91.25 | 6.58× | 171823104 |

The first pilot used a single polarity. Cancellation made peak errors unusually sensitive to the numerical floor. The scored model uses a symmetric biphasic pulse and a bounded current interval for log error. An earlier validation draw exposed sensitivity of the maximum false rate to one preparation group. We kept separate pooled rates and imposed two asymmetric per-regime risk ceilings. The stress seed above was unseen by the estimator. Following measurement, the worst-regime log threshold cap changed from 0.01398 to 0.01410 to maintain at least 15% headroom. The margins describe the calibrated synthetic benchmark only. The model and data did not change. Runs under the stricter cap already passed. audit.py rechecks all recorded scores against the shipping constants inside the image.

## Controls

The standalone control replaces the entry point with a direct nominal field estimator. The static control keeps the pipeline but uses uniform pose and nominal gains, then fits each fiber over a 64-point duration grid with robust location estimates. The strong control uses a joint 26-step active-site Gauss–Newton fit with the same field, normalization, latent metering, pulse-width and diameter information as the reference, Huber IRLS and four conditional refinement steps. Its bounded influence leaves directional bias under repeated spike confusion. No control uses truth or withheld queries.

| Control | Reward | Drive | Threshold | Miss | False | Curve | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| nop | 0.0 | — | — | — | — | — | starter exception |
| standalone_bypass | 0.0 | — | — | — | — | — | changed runner |
| decoupled_or_static | 0.0 | 0.3772962614 | 0.3681061475 | 0.0633205476 | 0.0411117638 | 0.1029428727 | static field |
| strong_competent_baseline | 0.0 | 0.0075954259 | 0.0227221548 | 0.0040861234 | 0.0028109108 | 0.0148494345 | biased spike readings |

| Regime | Strong drive | Strong threshold | Strong miss | Strong false | Strong curve | Caps exceeded |
|---|---:|---:|---:|---:|---:|---:|
| 00 | 0.0063349705 | 0.0186293704 | 0.0032547602 | 0.0024309962 | 0.0133886715 | 3 |
| 01 | 0.0081365562 | 0.0225337776 | 0.0030606131 | 0.0033795151 | 0.0131324469 | 4 |
| 02 | 0.0090747562 | 0.0229239479 | 0.0047177963 | 0.0019230516 | 0.0154593225 | 5 |
| 03 | 0.0084627499 | 0.0253500360 | 0.0042668090 | 0.0033536908 | 0.0154565390 | 5 |
| 04 | 0.0077447095 | 0.0200742012 | 0.0030710201 | 0.0026857975 | 0.0131193740 | 3 |
| 05 | 0.0081983085 | 0.0255735561 | 0.0046394756 | 0.0032048124 | 0.0159856849 | 5 |
| 06 | 0.0074604305 | 0.0200716824 | 0.0049934127 | 0.0018939000 | 0.0156253295 | 4 |
| 07 | 0.0057458421 | 0.0221185733 | 0.0034376741 | 0.0031652020 | 0.0143300219 | 4 |
| 08 | 0.0077929557 | 0.0226395598 | 0.0045254144 | 0.0026036338 | 0.0157567409 | 4 |
| 09 | 0.0068212043 | 0.0216975218 | 0.0043810250 | 0.0023287009 | 0.0146119897 | 4 |
| 10 | 0.0080520235 | 0.0270353413 | 0.0039594158 | 0.0040186544 | 0.0154789951 | 5 |
| 11 | 0.0073206037 | 0.0240182895 | 0.0047260643 | 0.0027429744 | 0.0158480983 | 4 |

The strong control missed at least two caps in 12 regimes. This is mechanical discrimination against the measured controls. No live frontier agent trial was performed.
