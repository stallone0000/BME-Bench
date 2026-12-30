# Role A verification for Round 1

## Scope

The task remains one paced ECG prior calibration and latent denoising workflow in T01_BSP. It runs entirely on ARM64 CPU in the neuro-signal environment. The frozen upstream revision and paper correspondence are in PROVENANCE.md. I reviewed the complete previous B-REPORT.md and retained the independent tensor calculations and the six immutable modules. The production path still computes the diffusion clean latent, executes MiniDecoderMSE, permutes the decoded tensor and evaluates dynamics, six frontal identities and all 16 spectral pairs. The same submitted simulator parameters generate every training target and clean held-out voltage. These are synthetic bench measurements, with no clinical performance claim.

## Why the previous solution fails

The winner recovered jitter, landmark geometry, endpoint drives, AR innovations and persistent offset steps by an offline per-panel fit. It used two initializations and guarded the query voltage. Even a perfect fit to the recorder channels now leaves the anatomical wiring, the acquisition transfer function and the unobserved chest trajectories unresolved. Its original five-array return is legal. It passes every shape, physical, repeatability and gradient test and fails on measured errors in all four regimes.

The private recovered files in a-controls/r0_winner/utils came from replaying the file edits at steps 10, 11, 14, 20, 24, 27, 43, 52, 53 and 59 of trial bme-161-iclr-se-diff-simulator-a__i8ZzeNE. The final printed excerpts agree. The original session did not export a workspace snapshot. The two SHA-256 values are 5efd2e2f933a4144ae0f5be277c3e54c25b9ab6b8e5dcc7c20b86e4578ee62cf (calibration) and 4d70738eac37f5c076643837aac2e9fa87cb422fb3dee2f9ab1084c98190208a (trainer). The installer copies these files unchanged. The archived_task replay matched every one of the original 72 regime scores and six pooled scores exactly at reward 1.0. See prove_recovery.sh and runs/r1/locked/recovery.log.

## Structural changes

* The generator releases one visit at a time. At each of five commits the fit receives the previous anatomical eta plus at most 9500 finite doubles of auxiliary memory. The verifier copies the result and completes its held-out training and waveform checks before requesting the next visit. A repeat after an unrelated subject checks the entire sequence and memory. The first visit establishes canonical wiring. Later visits can change terminal order while a chest reference imbalance propagates limb errors to the other plane. Two or three chest channels disappear completely, with additional one-sided challenge loss.
* Physical evolution occurs in 95 normalized waveform coordinates. Four common spatial and timing modes plus independent innovations move the hidden state. Per-visit instrumentation adds unknown low-pass lag, high-pass response, trigger errors, heteroscedastic colored noise, drift, motion steps and bursts. The query asks for the contemporaneous unfiltered anatomical state. Reference calibration propagates the joint uncertainty, compares competing cable assignments on ambiguous panels and estimates geometry, gains, lag and constrained clock deviations together. The solver gets the forward laws and absolute limits only.
* Four regimes cover repeated reconnection, slow instrumentation, high motion with heavier dropout, and amplified axis and recovery changes. Each has 48 subjects. A run covers 960 commits and 3840 held-out beats. Each visit gets a decoder input hook, full gradients for each of three losses and an independent frozen decoder for reference calculations. The six pooled and 24 regime limits include a separate blackout error. All earlier voltage, order, width and drive barriers stay hard. Only a zero-input smoke ships.
* The strong comparator has the same acquisition model, artifact treatment, permutation logic, nonlinear refinement and exact trainer. It carries marginal variance and uses the correct marginal process power for each coordinate while omitting spatial and posterior cross-covariances. The static control holds the full enrollment fit. The standalone path retains calibration and physical losses but substitutes differentiable interpolation and channel features for the decoder. The untouched starter runs only its smoke. The last two fail training, so their quantitative scores are unavailable.

## Frozen Docker runs

Receipts live under runs/r1/locked. Each used docker run --rm with no network, two CPUs and 4 GiB, plus the verifier's 3072 MiB combined peak RSS cap. Times include the full test shell. The two panels use root seeds 8429137 and 308161. Only the generator seed changes. Within each pair, all per-subject metrics, means and non-resource checks agree exactly. The slowest oracle took 145.579 seconds, leaving 4.12× under the 600 s limit. Highest oracle combined peak RSS was 1830.1 MiB.

| Run | Reward | Checks | Failed regimes | µV | mV/s | Atrial µV | Late µV | Outage µV | Guidance % | Seconds | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 17/17 | 0 | 4.6830 | 0.2339 | 3.5800 | 4.5529 | 6.2435 | 2.0058 | 144.76 | 1827.7 |
| dev2 | 1.0 | 17/17 | 0 | 4.6830 | 0.2339 | 3.5800 | 4.5529 | 6.2435 | 2.0058 | 120.46 | 1830.1 |
| fresh1 | 1.0 | 17/17 | 0 | 4.6643 | 0.2314 | 3.6314 | 4.5268 | 6.3029 | 1.9861 | 145.58 | 1827.5 |
| fresh2 | 1.0 | 17/17 | 0 | 4.6643 | 0.2314 | 3.6314 | 4.5268 | 6.3029 | 1.9861 | 117.71 | 1828.1 |
| r0_winner | 0.0 | 12/17 | 4 | 123.9661 | 8.0734 | 36.8682 | 76.9267 | 199.1900 | 74.7715 | 495.37 | 1894.4 |
| strong_competent_baseline | 0.0 | 12/17 | 4 | 8.8319 | 0.4740 | 4.5518 | 7.7863 | 19.2006 | 3.1085 | 122.85 | 1828.4 |
| decoupled_or_static | 0.0 | 12/17 | 4 | 23.7617 | 1.4595 | 7.4531 | 17.7012 | 29.3142 | 14.9066 | 80.61 | 1829.0 |
| standalone_bypass | 0.0 | 8/17 | 4 | — | — | — | — | — | — | 61.03 | 1768.6 |
| nop | 0.0 | 8/17 | 4 | — | — | — | — | — | — | 47.92 | 1731.5 |

## Continuous error and headroom

Parentheses give 100 × (1 − measured / ceiling), before display rounding. The range across both panels and all 30 comparisons per panel is 15.24% to 22.77%. The table uses the first run for each repeated pair. Contract ceilings were checked directly against the receipts.

| Run | Scope | Voltage µV | Slew mV/s | Atrial µV | Late µV | Outage µV | Guidance % |
|---|---|---:|---:|---:|---:|---:|---:|
| dev1 | pooled | 4.68296 (17.55%) | 0.23395 (17.04%) | 3.57995 (18.27%) | 4.55287 (17.37%) | 6.24348 (17.85%) | 2.00579 (17.12%) |
| dev1 | cable_reseat | 4.32056 (19.99%) | 0.22477 (20.29%) | 3.36525 (20.82%) | 4.06697 (19.63%) | 5.73433 (19.91%) | 1.92615 (21.38%) |
| dev1 | slow_front_end | 4.86497 (18.65%) | 0.22614 (18.66%) | 3.66310 (20.02%) | 4.86769 (18.60%) | 6.40720 (19.41%) | 1.96692 (18.05%) |
| dev1 | motion_dropout | 4.71074 (19.34%) | 0.24143 (16.75%) | 3.58194 (19.87%) | 4.52416 (19.64%) | 6.20502 (19.94%) | 2.02556 (16.64%) |
| dev1 | axis_excursion | 4.83558 (17.76%) | 0.24346 (16.91%) | 3.70951 (18.65%) | 4.75266 (16.77%) | 6.62736 (18.38%) | 2.10452 (16.82%) |
| fresh1 | pooled | 4.66434 (17.88%) | 0.23140 (17.94%) | 3.63136 (17.09%) | 4.52685 (17.84%) | 6.30289 (17.07%) | 1.98608 (17.93%) |
| fresh1 | cable_reseat | 4.37592 (18.96%) | 0.22418 (20.50%) | 3.42553 (19.40%) | 4.19278 (17.14%) | 5.93202 (17.15%) | 1.89216 (22.77%) |
| fresh1 | slow_front_end | 4.79439 (19.83%) | 0.22622 (18.63%) | 3.77488 (17.58%) | 4.77066 (20.22%) | 6.35298 (20.09%) | 1.94418 (18.99%) |
| fresh1 | motion_dropout | 4.60575 (21.13%) | 0.23194 (20.02%) | 3.54065 (20.79%) | 4.43790 (21.17%) | 6.04378 (22.02%) | 1.98728 (18.22%) |
| fresh1 | axis_excursion | 4.88128 (16.99%) | 0.24327 (16.97%) | 3.78436 (17.01%) | 4.70607 (17.58%) | 6.88277 (15.24%) | 2.12070 (16.18%) |

## Calibration and reproduction

The first pilot exposed ambiguous limb assignments on two subjects. The revised estimator compares a second plausible assignment with the same innovation criterion. The 22- and 36-subject pilot panels showed excessive variation on the guidance axis. Extending the panels in order to 48 subjects retained all original streams. The last pilot supplied the ceiling calibration before evaluating a new validation seed. No subject was discarded. Full panel receipts are distinct from development pilots. The validation workload file is compared byte for byte after replacing just the seed. Private audit_round1.py checked the generator geometry, data separation, timing, missingness, filter recursion, normalized state and all six terminal assignments. The two final panels contained 514 and 532 wiring changes.

Rebuild with ./verify.sh build, then run ./verify.sh dev1 dev2 fresh1 fresh2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop and ./prove_recovery.sh. Run python3 check_results.py for verdicts, counts, independent mean reconstruction and manifest checks. The build tag is bmebench-a-bme-161-iclr-se-diff-simulator-and-experie:r1. Clean it with docker rmi -f after testing. Public hashes are in PUBLIC-HANDOFF.md. Prior B and C decisions apply to Round 0 only.
