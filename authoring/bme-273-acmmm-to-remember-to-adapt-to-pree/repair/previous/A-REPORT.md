# Role A repair and verification

## What changed

The original oracle failed eight checks in the independent review. Its noise descriptor divided residual power by squared projector leverage. It also treated five modes as active even in near-dark calibration intervals. This could split returning cameras and discard the earlier full-excitation data. Two unrelated cameras with similar detector scales could also share a history. The resulting gain errors breached the hard guard 14 times.

The repaired evidence builder initializes from the diagonal of the orthogonal residual projector, with a floor for very small leverages. In white noise the projector is idempotent and its diagonal gives the retained noise fraction. For unequal channel variances this is only an initialization. Five whitened factor-analysis iterations subtract fitted common variance above the noise floor. The active rank is inferred anew from one to five. Each bank entry stores mean log variances, mean covariance, its five leading whitened spatial directions and a history of calibration spectra. The incoming clip is projected in that entry’s coordinates. The distance combines log-variance disagreement with excess unexplained energy. An inactive source need not be visible to match its camera.

The proposal uses a generalized eigenvector for the pilot pulse projection. The DCT-II spacing is 3 beats/min per bin. Bins 13 through 54 bracket both endpoints of the 40–160 range. The power-estimation band now also includes bin 13 and its noise compensation counts 100 bins. Excluding moving pulse harmonics from the covariance estimate lets the current clip track optical drift while earlier calibrations retain dormant interference patterns. A second eigenbeam and a noise-corrected amplitude estimate set the base head. Subtracting the decayed student accounts for the carried residual. The subsequent fixed adaptation still changes the head.

## Real execution and scope

The source mapping and exact private citation are in PROVENANCE.md. The seed suggested a GPU. A CPU port of the continual adaptation loop on tracked RGB regions fits two cores without checkpoints or patient data. This measures engineering performance on optical phantoms. It makes no clinical accuracy claim.

Each independent stream starts with zero residuals and empty memory. The worker runs the two installed hooks on a calibration exposure. The grader checks source integrity and independently runs the fixed adaptation code. Spatial crops, temporal and spectral consistency, reduced Fisher protection, a weighted teacher spectrum, gradient alignment and teacher EMA precede the blind measurement. Both predicted and latent waveforms pass through the single-clip Hann power calculation. A standalone waveform never enters scoring. The private regression also exercises the installed workspace trainer directly, checks every setup assignment, counts nonzero student corrections relative to decay alone and tests DCT bins 13, 14, 15, 53 and 54. Setup labels are used only in the external diagnostic.

The 12 regimes cover steady optics, returning illumination, returning motion, two- and three-camera revisits, cardiac-band jamming, anisotropic detector noise, burst motion, chromatic shifts, transfer drift, extreme rates and coupled interference. Each has 16 streams of 12 calibration and measurement pairs. Frames are synchronous and zero-indexed at 30 Hz within each 300-sample clip. The contract fixes region and color order, independent exposure timing, wraparound crop order, stable tie handling, full-window centering, no padding or lag correction, engine precision and reset timing. Scoring uses five pooled losses and separate regime caps. The regime gain loss adds twice the noise mean divided by √300. Every committed gain must lie in [0.2, 1.8].

## Verification design

All runs use the approved ARM64 development image, no network, the required thread environment, two CPU cores and a 3 GiB cgroup limit. The verifier sets PyTorch to one thread internally. The 600 s timeout covers the whole verifier. Tests use the real worker and test.sh. The native Harbor schema was validated separately. Role B's original Harbor results predate this repair.

The initial diagnostic using repeated residual projection still split dormant visits. Replacing those iterations with diagonal factor analysis resolved the splits. The repaired setup matcher was first checked against the unmodified independent verifier and a pilot resample. The pilot is calibration data. The before-repair verifier hashes and original phantom source are preserved in repair/. The final grading revision synchronized numerical ceilings in the public contract and the verifier together. It retained the same formulae, guard, physical generator, regime schedules, development seeds, worker and engine. Nine limits are tighter than the original contract. The regime motion limit was recalibrated upward, as detailed below. The fresh suite was sampled after calibration. The unstratified draw resamples the suite and isolation probes. Each final suite runs twice in separate containers.

The first post-pilot draw (40061075892616386, probe 897590755139957458) passed 22/22 twice. Its pooled margins were 19.01–21.07%. The high-noise regime gave 27.70% adjusted gain, 26.89% noise and 30.16% spectral margin against intermediate caps 0.071, 0.462 and 0.0445. Those three caps were tightened. The draw is retained in repair/calibration/ as calibration evidence and excluded from final validation. These draws preceded the additional pilot and drift fixes. The observed headroom describes these particular experiments. The worst of 12 regime means is sensitive to sampling, especially the 16 high-noise camera streams.

The next unstratified draw (386818735998009288, probe 2964033990449656) passed the binary gate. All five pooled losses and four regime maxima met the target margins. The R07 adjusted gain loss was 0.050009 versus 0.058069 on development. Even the smallest ceiling giving 15% on development would allow over 26% on this draw. The adjusted gain cap was tightened from 0.0695 to 0.069 to keep this secondary check below 28%. This draw remains visible as an additional sensitivity check.

The independent stress suite uses matched sampling to test transfer under comparable optical difficulty. For each development camera, the private sampling script computes the theoretically attainable detector RMS with perfect knowledge of the static transfer matrix. This is the reciprocal norm of the whitened pulse sensitivity after projection away from the four whitened nuisance directions. Only that scalar is retained per camera. For each target the sampler accepts the first new camera within 4% of its target or the closest of 128 attempts. The rule applies identically across all regimes. This is independent conditional sampling. No solver outputs or losses enter the sampler. New cameras, noise, physiological signals, excitation histories and transfer perturbations are generated. The public task and grading distribution remain unchanged by the private stress sampler.

This matched draw (926982796455448971, probe 1011843306554818687) exposed a third failure on the first exposure of an in-band interference stream. A very energetic noncardiac mode won the pilot search. Its inferred response to the nominal perfusion vector was low. The pilot selection now discounts weakly aligned generalized eigenvectors using their squared sensitivity to that vector per unit norm, saturating at one. The final projection still uses the measured signal covariance. The matched draw is retained as a regression, with a separate independent draw for validation. The intermediate regime light ceiling of 0.096 was stricter than intended on that regression and was corrected to 0.101.

The pre-alignment trials in repair/prealignment/ include an overloaded 161.92 s run. For these small eigensystems, busy-waiting for worker threads can cost more than the arithmetic. The final Docker environment requests passive OpenMP waits and a short OpenBLAS thread timeout. The manual runs retain all four two-thread settings. The scheduling options leave score calculations unchanged.

The first validation draw (1020445637613782252, probe 820101423209800275) passed, with worst spectrum 0.0367914. This was only 14.44% below 0.043. The intermediate spectrum cap of 0.044 is still tighter than the original 0.0515. This is calibration evidence, labeled validation in the logs.

The next matched draw (663624583158425587, probe 277350523636128947) passed twice but had only 9.82% margin for motion. A fixed square-root weighting of recent history improved jamming performance yet worsened rapid drift. The final solver estimates drift by measuring how much whitened energy escapes the subspace of preceding exposures in this setup. It averages scatter estimates in stable periods and increases the latest exposure’s weight when that residual rises.

The final solver passed the development set and all three matched calibration draws before the last ceiling adjustment (repair/adaptive/). Worst motion across these draws was 0.06777, just 12.55% below 0.0775. The regime motion ceiling is now 0.0805. Pooled motion tightened from 0.066 to 0.0635. The intermediate regime light ceiling tightened further to 0.0985. On the earlier jammer regression the new light ceiling leaves less than 15% headroom. The original independent grader also runs separately from the revised one. The next independent matched draw (holdback) was generated after fixing the algorithm. Its maximum spectrum loss of 0.038039 gave only 13.55% margin. The regime spectrum limit was set to 0.045. The blind suite was drawn after that change. Development, holdback and control scores from the stricter 0.044 run were also checked against the final cap. No verdict changed. All preliminary measurements are retained. The margin targets on development and the blind suite describe specific samples and cannot guarantee the same slack on every random draw.

The blind run (170226918961110234, probe 864016421622732046) gave 24.75% worst-light margin. The regime light ceiling was tightened from 0.0985 to 0.097. The holdback and blind draws are consequently calibration checks, with headroom reported against the final contract. The confirmation draw uses an independent seed after all solver and ceiling changes. Both confirmation runs use the same matched sampling protocol and the final limits. The unstratified draw is a separate diagnostic with a larger margin on adjusted gain and spectrum. The original physical generator in tests/ remains unstratified.

## Interpretation of the final check

The confirmation suite achieved the 15–24% target on four of five pooled losses and four of five worst-regime values. Pooled gain (26.49%) and worst light (24.30%) have more margin than targeted. All ten are between 15% and 28%. The earlier unstratified diagnostic also has two values above 24%. These results satisfy the four-axis criterion but do not establish uniform 15–24% headroom on all ten quantities across arbitrary draws. The limits were frozen before confirmation.

Development uses base 741900 and probe 918273. Pilot and independent stress seeds (suite, probe) are (1060008503460643504, 155620491540504373) and (639548077934832663, 771186331586280323).

Headroom is 100 × (ceiling − loss) / ceiling. Worst denotes the largest of 12 regime values on that axis. Comparisons precede rounding.

## Continuous losses

| Scope | Axis | Original cap | Final cap | Dev | Margin | Holdback | Margin | Blind | Margin | Confirmation | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pooled | gain | 0.015 | 0.0116 | 0.0093035 | 19.80% | 0.0089865 | 22.53% | 0.0088414 | 23.78% | 0.0085278 | 26.48% |
| Pooled | light | 0.093 | 0.077 | 0.0614638 | 20.18% | 0.0615260 | 20.10% | 0.0597517 | 22.40% | 0.0614123 | 20.24% |
| Pooled | motion | 0.066 | 0.0635 | 0.0501140 | 21.08% | 0.0505626 | 20.37% | 0.0504054 | 20.62% | 0.0503762 | 20.67% |
| Pooled | noise | 0.305 | 0.295 | 0.2392183 | 18.91% | 0.2383513 | 19.20% | 0.2381006 | 19.29% | 0.2381155 | 19.28% |
| Pooled | spectrum | 0.0355 | 0.0295 | 0.0240179 | 18.58% | 0.0237649 | 19.44% | 0.0235342 | 20.22% | 0.0236075 | 19.97% |
| Worst | gain_adj | 0.073 | 0.069 | 0.0580886 | 15.81% | 0.0533500 | 22.68% | 0.0554992 | 19.57% | 0.0548820 | 20.46% |
| Worst | light | 0.1195 | 0.097 | 0.0751729 | 22.50% | 0.0784294 | 19.14% | 0.0741227 | 23.58% | 0.0734282 | 24.30% |
| Worst | motion | 0.0775 | 0.0805 | 0.0623981 | 22.49% | 0.0619438 | 23.05% | 0.0657140 | 18.37% | 0.0612108 | 23.96% |
| Worst | noise | 0.478 | 0.45 | 0.3695228 | 17.88% | 0.3697734 | 17.83% | 0.3671967 | 18.40% | 0.3708509 | 17.59% |
| Worst | spectrum | 0.0515 | 0.045 | 0.0354276 | 21.27% | 0.0380389 | 15.47% | 0.0348799 | 22.49% | 0.0371635 | 17.41% |

## Sampling sensitivity at the final ceilings

| Draw | gain | light | motion | noise | spectrum | Max gain_adj | Max light | Max motion | Max noise | Max spectrum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Jammer regression | 22.11% | 18.64% | 19.17% | 19.20% | 18.58% | 21.69% | 11.77% | 21.71% | 17.94% | 19.92% |
| Spectrum calibration | 22.02% | 19.28% | 19.72% | 19.24% | 18.23% | 21.05% | 18.66% | 15.81% | 18.58% | 18.97% |
| Drift calibration | 19.73% | 20.20% | 16.27% | 19.32% | 18.02% | 21.50% | 22.44% | 17.08% | 18.02% | 18.82% |
| Unstratified draw | 22.38% | 21.06% | 18.90% | 20.97% | 21.23% | 27.33% | 21.61% | 23.54% | 22.01% | 25.53% |

## Execution checks

| Run | Reward | Passed | Guard failures / 2304 | Verifier s | RSS MiB | Cgroup peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| frozen | 1.0 | 22/22 | 0 | 38.957 | 1676.23 | 1247.1 |
| fresh1 | 1.0 | 22/22 | 0 | 30.41 | 1675.82 | 1247.0 |
| fresh2 | 1.0 | 22/22 | 0 | 32.465 | 1675.08 | 1246.8 |
| dev1 | 1.0 | 22/22 | 0 | 37.878 | 1676.38 | 1249.1 |
| dev2 | 1.0 | 22/22 | 0 | 29.677 | 1675.05 | 1247.6 |
| holdback1 | 1.0 | 22/22 | 0 | 31.203 | 1675.64 | 1247.1 |
| holdback2 | 1.0 | 22/22 | 0 | 41.777 | 1676.04 | 1247.0 |
| blind1 | 1.0 | 22/22 | 0 | 37.667 | 1675.65 | 1246.8 |
| blind2 | 1.0 | 22/22 | 0 | 34.465 | 1675.92 | 1247.2 |
| confirmation1 | 1.0 | 22/22 | 0 | 40.211 | 1676.15 | 1248.2 |
| confirmation2 | 1.0 | 22/22 | 0 | 35.256 | 1675.66 | 1247.8 |

Frozen uses the original independent verifier. The fresh rows measure the additional unstratified draw on the final solver. Development, unstratified, holdback, blind and confirmation suites each reproduced the full-precision loss vectors for every regime and the pool across two runs. Each passed both source hashes, worker startup, isolation, finite output, memory and gain checks. The 600 s timeout is 14.4 times the longest final verification.

## Installed trainer regression

| Suite | Correct assignments | Active corrections | Max norm ≤2 | Min gain ≥0.2 | Max gain ≤1.8 |
| --- | --- | --- | --- | --- | --- |
| dev | 2304 | 1760 | 0.766568 | 0.890153 | 1.0961 |
| holdback | 2304 | 1776 | 0.734292 | 0.914456 | 1.080503 |
| blind | 2304 | 1782 | 0.732913 | 0.917072 | 1.062735 |
| confirmation | 2304 | 1767 | 0.693727 | 0.912484 | 1.05561 |

## Baseline design

Private controls in a-controls/ include the untouched starter, an independent chrominance rate extractor with no hooks, a static loaded minimum-variance beam, and a generalized eigenbeam with a high-frequency noise estimate and candidate ranking. The last control, strong_competent_baseline, uses the full repaired factor analysis, spatial change detector, history-weighted harmonic exclusion, beamforming, power correction and student compensation. It retains only the current camera history and resets at a detected switch. This isolates the value of keeping inactive camera histories. No control modifies the scoring engine.

## Control results

| Control | Reward | Passed | Gain | Light | Motion | Noise | Spectrum | Regimes over ≥2 caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 4/22 | — | — | — | — | — | — |
| standalone_bypass | 0.0 | 4/22 | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 5/22 | 0.2465855 | 0.5000781 | 0.4937675 | 0.3322583 | 0.2507038 | 12 |
| spectral_gevd | 0.0 | 6/22 | 0.2357056 | 1.7802573 | 1.2752782 | 0.2054481 | 0.6656328 | 12 |
| strong_competent_baseline | 0.0 | 15/22 | 0.0098975 | 0.2034018 | 0.1347876 | 0.2379720 | 0.0813846 | 4 |

Dashes indicate that no proposal reached the grader. The regime count includes only numerical ceilings, excluding guard violations.

## Strong control by regime

| Regime | gain_adj | light | motion | noise | spectrum | Caps exceeded |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 0.0300639 | 0.0532443 | 0.0414495 | 0.2135574 | 0.0194359 | — |
| R02 | 0.0316305 | 0.0491449 | 0.0469924 | 0.2232654 | 0.0211221 | — |
| R03 | 0.0345879 | 0.0552827 | 0.0421967 | 0.2274265 | 0.0210664 | — |
| R04 | 0.0362939 | 0.3679856 | 0.2977812 | 0.2289121 | 0.1474680 | light, motion, spectrum |
| R05 | 0.0368481 | 0.6727120 | 0.4202611 | 0.2173151 | 0.2589757 | light, motion, spectrum |
| R06 | 0.0361154 | 0.0705517 | 0.0623981 | 0.2254555 | 0.0275551 | — |
| R07 | 0.0580886 | 0.0631139 | 0.0501236 | 0.3695228 | 0.0354276 | — |
| R08 | 0.0332850 | 0.0539513 | 0.0424151 | 0.2207068 | 0.0201356 | — |
| R09 | 0.0352621 | 0.4359641 | 0.0519536 | 0.2191845 | 0.1281601 | light, spectrum |
| R10 | 0.0332740 | 0.0713130 | 0.0567523 | 0.2213621 | 0.0218270 | — |
| R11 | 0.0393761 | 0.0650731 | 0.0567143 | 0.2258216 | 0.0263965 | — |
| R12 | 0.0436883 | 0.4824844 | 0.4484138 | 0.2631348 | 0.2490453 | light, motion, spectrum |

Run ./gate and ./regress here, followed by audit.py with the Harbor interpreter and finish.py. Logs are in repair/. Remove the named development image after verification. No frontier model trial was run.
