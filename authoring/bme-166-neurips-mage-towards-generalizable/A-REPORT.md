# Round 2 streaming scalp EEG recovery

The evolution baseline is `easy-pool/bme-166-neurips-mage-towards-generalizable__round-1`. The earlier B and C reviews used their own repair numbering. I read the existing B report in full before editing and retained the pre-change authoring files in `round-2/history/`. The task stays a single receiver method on the same CPU instrument.

## What changed

The archived decoder could fit each lead's waveform and two contact parameters per second, then propagate common-average predictor uncertainty to the next epoch. The revised auxiliary channel now subtracts a saturated 7–14 Hz projection of the **current** 19-lead average of the loaded waveforms. Loading also controls how strongly each electrode receives that reference. Changing one estimated gap, skew or load affects the evidence on every lead in that second.

After cancellation and predictive subtraction, a nonlinear compressor uses an additional persistent setting for every lead and second position. Its next setting depends on the pre-cancellation loaded waveform. The existing predictor instead depends on the clean common-average signal. Both persist through the changes of contact and source at epochs 4 and 8. The receiver commits without seeing future inputs. The reference generator never substitutes those commits for the true transmitter state.

The fine link loses its circular-buffer position independently per lead and second. The shift crosses scales after noise and damage. Two unknown damaged packets share the same eleven-slot frame. Low-precision packets retain their logical positions. A receiver sees neither the shift nor the damage flags. The measurement and commit interface, 200 Hz sample rate, 19 leads, 40% missing samples, per-lead energy bound and wall-time budget are unchanged.

The five error axes cover missing-sample voltage, slope on 18 longitudinal bipolar derivations, 8–30 Hz waveform content, local peak deviation and the full frozen representation. The new slope cost involves two electrodes at adjacent times. The scorer applies all four recording limits and a stricter pooled limit for each axis. It takes a separate maximum over all twelve four-epoch period means on each axis, so a bad period cannot disappear into the pooled average. Absolute ceilings replace the old common period multiplier. The earlier duplicated individual period and maximum checks are now a single maximum comparison per axis. All period means are retained. The public contract gives every formula, threshold and hard constraint. The public smoke uses one sinusoid and checks only the interface and preservation of received samples.

## Grounding and implementation

The local checkout resolves to `7afdd50935b5953bf15ba3af02f1f3988bd86154`. The protected backbone, tensor stream and layout, instrument loader and CPU base match the archive. The new comparison to the upstream checkpoint matched every byte of 449 state arrays with 663,006 entries. The original learned temporal and spectral patch branches generate the side channel. The six-layer channel/time encoder and signal-dependent aggregator score both unfiltered traces with the clean weights. The generator synthesizes EEG, contact motion and telemetry errors. No claim of patient validation is made. See `PROVENANCE.md` for the paper and source mapping.

The private receiver screens Fourier constraints for poor conditioning, fits a smooth initial trace, then uses the installed weights to linearize the feature measurements. It compares circular alignments on the nine best-supported packets and refines damage support across scales. The common reference has 16 real Fourier coordinates per second. A bordered normal system eliminates each lead's local variables and enforces consistency of all 64 shared coordinates together with the linearized energy constraints. The final projection alters only the gaps. Both filters advance from the recovered waveform and estimated contact response.

The verifier launches a persistent worker, creates a fresh instrument per recording, and checks a two-epoch prefix twice. Even the replay prefix is generated one epoch at a time. The parent keeps the targets and executes the frozen prefix independently. Worker replies are JSON metadata and a plain float buffer. The parent hashes the 48 scored commits in order. Frozen file and model checks, comparison of input bytes, shape and dtype, and the one-epoch pipe protocol protect normal execution. The worker shares the container with the grader. The access rules still matter against hostile code with container-root privileges.

## Calibration and independent checks

The development generator extends the archived blind workload with new seeds and physics. The first pilot used the old limits, including the obsolete single-lead slope ceiling, and scored 40/58. Those measurements informed the new limits. The reference code is byte-identical to `round-2/pilot.py`. The complete task was locked before drawing the five fresh 48-bit seeds. The validation copy differs only in those seed literals. No seed screening, validation retuning, score rescaling or precomputed solutions were used.

The separate Docker probe in `round-2/physical.py` reconstructed the active reference and both histories with a two-sided FFT and independent reflected filtering. Across 96 scored epochs the maximum discrepancy at the embedding input was below 1.2e-7. Every final mask passed validation. Each of 7,296 lead-second frames had a unique alignment with nine packets agreeing to 1e-4 per word. All eleven shift positions appeared in every recording. The probe recomputed the five scores independently on a zero-filled test trace at the end of each recording. These are private consistency checks only.

A separate history probe replayed the first five epochs of the balanced development recording. Keeping only the most recent two innovations yielded identical samples through epoch 2. At epoch 3, the first call where the truncated controller could differ, its missing-voltage error reached 80,136 ppm against 102 ppm for full history. After the contact reset at epoch 4, the errors were 108,711 and 108 ppm respectively. This measures the cost of truncating state on this stream. The two recursive updates only require fixed-size storage. See `round-2/history_probe.log`.

## Docker acceptance results

All four final runs of `solution/solve.sh` passed 46/46 with reward 1.0. Each call passed input preservation, finite float32 output, amplitude and power checks. The two repeated suites each produced identical hashes over all 48 committed traces and identical unrounded scores. Across all 30 comparisons on each suite the minimum and maximum margins are **17.16% and 22.93%**. Margin is 100 × (1 − measured / ceiling). It applies to the error ceilings. Resource budgets and hard physical invariants are reported separately.

| Suite | Verifier s | Whole test.sh s | Longest call s | Peak RSS MiB | Commit SHA-256 |
|---|---:|---:|---:|---:|---|
| oracle-dev-1 | 122.764 | 126.515 | 3.652 | 615.9 | `eb3cdac67ea4f945b8aa4eebbe2d35080401bc8000299fde02a3959704e5b27f` |
| oracle-dev-2 | 108.462 | 110.841 | 2.770 | 619.2 | `eb3cdac67ea4f945b8aa4eebbe2d35080401bc8000299fde02a3959704e5b27f` |
| oracle-fresh-1 | 99.383 | 102.172 | 3.189 | 618.0 | `80382f828001a3394b9b9ea8f814d84beae86c21d0155e59d13f9b9619b6db19` |
| oracle-fresh-2 | 101.507 | 104.146 | 2.634 | 618.0 | `80382f828001a3394b9b9ea8f814d84beae86c21d0155e59d13f9b9619b6db19` |

The slowest verification used 122.76 of 560 seconds (**4.56×**). Including Python startup and the shell script, the slowest test used 126.52 of 600 seconds (**4.74×**). Maximum container memory was 713.1 MiB.

Errors are in millionths. The last row uses the maximum across all period means separately for each metric.

| Scope | Metric | Ceiling | Dev | Dev margin | Fresh | Fresh margin |
|---|---|---:|---:|---:|---:|---:|
| 36,40,32 | Voltage | 138 | 108.174 | 21.61% | 109.432 | 20.70% |
| 36,40,32 | Bipolar slope | 107.5 | 84.696 | 21.21% | 85.620 | 20.35% |
| 36,40,32 | Rhythm | 52.5 | 40.994 | 21.92% | 41.475 | 21.00% |
| 36,40,32 | Local peak | 401 | 314.844 | 21.49% | 317.778 | 20.75% |
| 36,40,32 | Representation | 41.8 | 32.471 | 22.32% | 32.678 | 21.82% |
| 40,40,44 | Voltage | 139 | 113.637 | 18.25% | 107.678 | 22.53% |
| 40,40,44 | Bipolar slope | 108 | 88.021 | 18.50% | 83.250 | 22.92% |
| 40,40,44 | Rhythm | 52.6 | 43.016 | 18.22% | 41.507 | 21.09% |
| 40,40,44 | Local peak | 404 | 330.834 | 18.11% | 311.346 | 22.93% |
| 40,40,44 | Representation | 42.1 | 34.404 | 18.28% | 33.160 | 21.24% |
| 32,36,40 | Voltage | 145 | 119.805 | 17.38% | 112.341 | 22.52% |
| 32,36,40 | Bipolar slope | 113 | 93.610 | 17.16% | 88.055 | 22.08% |
| 32,36,40 | Rhythm | 54.8 | 45.038 | 17.81% | 42.252 | 22.90% |
| 32,36,40 | Local peak | 422 | 348.684 | 17.37% | 325.695 | 22.82% |
| 32,36,40 | Representation | 43.3 | 35.304 | 18.47% | 33.903 | 21.70% |
| 40,32,36 | Voltage | 140 | 109.973 | 21.45% | 113.079 | 19.23% |
| 40,32,36 | Bipolar slope | 109 | 85.258 | 21.78% | 87.338 | 19.87% |
| 40,32,36 | Rhythm | 53.2 | 42.220 | 20.64% | 43.198 | 18.80% |
| 40,32,36 | Local peak | 408 | 320.386 | 21.47% | 326.570 | 19.96% |
| 40,32,36 | Representation | 42.5 | 33.879 | 20.28% | 34.590 | 18.61% |
| Pooled | Voltage | 137 | 112.897 | 17.59% | 110.632 | 19.25% |
| Pooled | Bipolar slope | 106.5 | 87.896 | 17.47% | 86.066 | 19.19% |
| Pooled | Rhythm | 51.9 | 42.817 | 17.50% | 42.108 | 18.87% |
| Pooled | Local peak | 398 | 328.687 | 17.42% | 320.347 | 19.51% |
| Pooled | Representation | 41.3 | 34.014 | 17.64% | 33.583 | 18.69% |
| Worst period | Voltage | 156 | 126.721 | 18.77% | 122.862 | 21.24% |
| Worst period | Bipolar slope | 122 | 98.440 | 19.31% | 96.472 | 20.92% |
| Worst period | Rhythm | 59.3 | 47.794 | 19.40% | 46.465 | 21.64% |
| Worst period | Local peak | 456 | 374.016 | 17.98% | 361.790 | 20.66% |
| Worst period | Representation | 46.5 | 38.418 | 17.38% | 36.622 | 21.24% |

## Counterexamples and attribution

The submitted workspace was absent from the trial artifacts. The source edits recorded by the trial were replayed against the archived starter. The intermediate source printout matched. The restored receiver then passed **58/58, reward 1.0** against the untouched archived tests. All original per-recording, per-period, pooled, worst and ratio values matched the trial exactly. The new verifier ran the identical two files without an adapter. See `a-controls/r1_winner/README.md`, both gate logs, `round-2/harbor-r1.json` and the comparison in `round-2/verify.py`.

All five waveform-producing controls completed all 52 calls, passed the 16 non-quality checks and failed all 30 error ceilings. The starter failed on the expected unimplemented method. The table gives pooled errors and the number of periods exceeding all five worst-period limits.

| Control | Reward | Voltage | Bipolar slope | Rhythm | Local peak | Representation | Periods | Verifier s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 767988.03 | 485610.08 | 323298.79 | 2161608.46 | 281617.92 | 12 | 286.43 |
| strong_competent_baseline | 0.0 | 280.84 | 216.81 | 108.08 | 816.40 | 84.79 | 12 | 149.88 |
| decoupled_or_static | 0.0 | 337984.50 | 245805.94 | 128936.22 | 950332.56 | 110410.77 | 12 | 157.68 |
| two_epoch_history | 0.0 | 121106.81 | 92946.73 | 46165.60 | 352731.96 | 37807.35 | 12 | 168.14 |
| standalone_bypass | 0.0 | 113290.89 | 50290.67 | 53481.28 | 328796.72 | 59022.07 | 12 | 19.87 |
| nop | 0.0 | — | — | — | — | — | — | 2.13 |

* `r1_winner` uses the original band-limited inverse, learned Jacobians, predictor covariance propagation and exact packet budget.
* `strong_competent_baseline` updates both histories, tests all circular shifts, applies the correct damage budget, solves for skew and loading and enforces energy. It recomputes the active reference after each iteration, keeping it fixed during each local solve. This isolates the effect of accounting for changes of reference inside the joint update.
* `decoupled_or_static` retains the full coupled single-epoch solver and starts both filters afresh for every epoch.
* `two_epoch_history` keeps the two latest innovations in both recurrences with their true decay coefficients. It is identical to the reference through epoch 2.
* `standalone_bypass` fits the Fourier, smoothness and energy constraints using only the observed voltage.
* `nop` leaves the starter untouched.

The first two controls exceeded every recording limit as follows. Each value is the ratio to that regime's own ceiling.

| Control | Widths | Voltage | Bipolar slope | Rhythm | Local peak | Representation |
|---|---|---:|---:|---:|---:|---:|
| r1_winner | 36,40,32 | 5588.19× | 4518.16× | 6182.26× | 5393.47× | 6711.18× |
| r1_winner | 40,40,44 | 5435.05× | 4438.32× | 6044.54× | 5286.01× | 6625.83× |
| r1_winner | 32,36,40 | 5373.32× | 4363.48× | 6011.35× | 5212.13× | 6591.05× |
| r1_winner | 40,32,36 | 5472.71× | 4443.36× | 6038.76× | 5266.14× | 6625.99× |
| strong_competent_baseline | 36,40,32 | 1.90× | 1.90× | 1.92× | 1.90× | 1.87× |
| strong_competent_baseline | 40,40,44 | 1.51× | 1.50× | 1.54× | 1.52× | 1.51× |
| strong_competent_baseline | 32,36,40 | 2.45× | 2.43× | 2.48× | 2.45× | 2.42× |
| strong_competent_baseline | 40,32,36 | 2.11× | 2.08× | 2.15× | 2.09× | 2.17× |

## Reproduction

Use the ARM64 CPU base and build the task environment with the tag `bmebench-a-bme-166-neurips-mage-towards-generalizable:r2`. The private `gate` runner accepts the control name or oracle, suite dev, fresh or archived, and a new run ID. Each run uses two CPUs, a 4 GiB memory limit, no network, auto-removal and all four requested thread variables set to 2. The verifier initializes its numerical libraries single-threaded as specified in the contract. The strong, static and two-epoch controls used affinity 0-4,12-14. Other final gates used 7-11,15-19. The task is CPU-only. The manual tag was removed and the cleanup check found no residual task container.

Use `python3 -B round-2/verify.py` for the evidence checks. The private `round-2/` folder contains the lock, seed draw, fresh tests, physical audit, control receipts and timing logs. The public manifest and prohibited-string scan include all binary content. Role A ran the Docker entrypoints directly. Independent Role B verification and a new solver trial remain separate.
