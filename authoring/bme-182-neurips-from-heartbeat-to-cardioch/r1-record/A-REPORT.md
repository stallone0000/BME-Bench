# Round 1 engineering report

All eight oracle runs passed. Binding accuracy margins were 15.17% to 22.49% over four seeds. The largest margin among the 144 individual regime and metric combinations was 27.88%. The slowest oracle run took 82.594 seconds, giving a factor of 6.90 against the internal clock. All seven negative controls failed. The recovered prior winner passed the archived verifier and missed all six accuracy limits in every new regime.

## Decision and scope

The two-process online reconstruction task is ready for independent Role B review. The previous B and C reports concern Round 0. Round 1 reuses the calibrated instrument and adapts the earlier verifier for the streaming contract. This is a Role A Docker evaluation. No new Harbor solver result is claimed.

The rig has 32 independent rows, each with 16 consecutive 1200 ms beats per regime. The six runs contain 3,072 scored beats, 22,118,400 voltage samples before masking, 196,608 signed displacement measurements and 29,491,200 frame-vertex positions. A generator yields one tick and resumes only after acquisition, reconstruction and scoring have committed. The two child processes see read-only arrays. Two small outage runs with different row counts repeat in reverse order. The reference runs separately, with its own encoder and geometry code. It checks the fixed source prefix and phantom digest. Every beat has hard bounds on state, displacement and cyclic frame motion and must preserve orientation on all 168 scored triangles. Neither the process boundary nor the file policy purports to sandbox malicious code running as root.

The unobserved fixture displacement moves the phase-encoded probe. The electrode carrier relaxes toward that displacement over successive beats. Its loading lies in the same spatial subspace as the heart signal. True tissue motion depends on the clean ECG and reserve, and the measured projection folds after probe drift, track offsets and outliers. Treating an entire batch as one trajectory would mix independent hearts. The beat-to-beat voltage increment compares irrevocable estimates. The delay metric compares all 66 pairs of the three reference-relative bands. Both the true and predicted surfaces use the clean II clock even under a prolonged II outage.

## Grounding and implementation

The source pin, license and scientific scope are in PROVENANCE.md. The executable trees of both extracted methods match the pinned encoder via prove.py. A Docker equivalence check compared voltage, delay, projected tracks and positions with the independent renderer at absolute and relative tolerance 1e-12. Exact-state score was zero error. Removing phase features at the same latent state changed the position by 0.68025 mm vector RMS and the ideal tracks by 0.51939 mm RMS. See results/r1/gate_mechanism/log. The new acquisition physics are synthetic engineering stress tests. No patient data or pretrained generator is required.

The oracle retains the colored-noise pulse and baseline fit. It propagates the joint mean and covariance of 25 heart coefficients, three fixture displacements and three electrode loads per rig. The voltage likelihood acts on loaded coefficients. Competing contact hypotheses use leave-one-contact-out covariance across all four observables. The projected displacement likelihood uses periodic residuals and eliminates the shared track intercept. Local motion derivatives use band translations, with repeated evaluations of the actual calibrated delays. The persistent estimate resets at tick zero. Only public inputs enter the estimator.

## Reconstruction of the previous winner

The private r0_winner directory contains both complete submitted modules, run.sh, the original Harbor result, replay.py and a hash log. The replay uses the ten file-edit commands from the successful session against the archived starter. No changes to either module were made for the new protocol. The phantom and encoder starter are unchanged. The zero legacy rho vector correctly expresses independence between neighboring rows.

The same modules passed 39/39 archived checks in 184.36 s. All 72 historical regime values and all six pooled scores match the original trial exactly. In Round 1 the same code completed all six regimes and failed 6 accuracy checks. All boundary, determinism, resource and physical checks passed for that submission. The old approximation can absorb electrode loading as physiology, treats folded values as ordinary displacements and cannot use earlier ticks.

## Docker discrimination

Each row uses its own clean container and the final checks. Columns after the time are pooled errors in contract order. A dash means the submission provided no result for that interface. The `results/r1/gate_*` directories include exact case details, results.json and reward.txt under verifier/. The winner directory there is gate_winner.

| Trial | Reward | Regimes failing accuracy | Seconds | Voltage | Change | Delay | Position | Velocity | Area |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 0 | 75.54 | 0.00767266 | 0.00836094 | 1.29245 | 0.17641 | 0.886148 | 0.00668478 |
| r0_winner | 0.0 | 6 | 295.64 | 0.0681712 | 0.0379261 | 10.3087 | 1.18142 | 5.90266 | 0.0446279 |
| strong_competent_baseline | 0.0 | 6 | 75.02 | 0.0139804 | 0.0188593 | 2.01075 | 0.20108 | 1.09524 | 0.00765662 |
| joint_cauchy | 0.0 | 6 | 73.06 | 0.0100142 | 0.0118258 | 1.56395 | 0.186143 | 0.966557 | 0.00706599 |
| decoupled_or_static | 0.0 | 6 | 76.03 | 0.0180597 | 0.0213254 | 2.44527 | 0.24941 | 1.32702 | 0.00949251 |
| no_memory | 0.0 | 6 | 81.08 | 0.0265399 | 0.0252021 | 3.48016 | 0.263461 | 1.5874 | 0.010097 |
| standalone_bypass | 0.0 | – | 3.34 | – | – | – | – | – | – |
| nop | 0.0 | – | 2.35 | – | – | – | – | – | – |

The strong baseline has the oracle frontend, full joint covariance prediction, nonlinear tracking fit, fold correction and offset elimination. It uses graduated Huber weights for electrical residuals. The Cauchy variant uses a redescending loss. The static variant retains the exact unconditioned pose and carrier covariance at each tick and fits the current observations jointly. It has no observation history. The rigid-fixture variant keeps the temporal filter and assumes instantaneous electrode response. The standalone variant runs the complete solver behind its own entry point, passes a local interface example and leaves the required modules unimplemented. The no-op uses the untouched image.

| Acquisition load | Strong baseline missed limits | Previous winner missed limits |
|---|---|---|
| contact | voltage_mv, change_mv, delay_ms, vel_mm_s | voltage_mv, change_mv, delay_ms, pos_mm, vel_mm_s, rel_area |
| reference | voltage_mv, change_mv, delay_ms | voltage_mv, change_mv, delay_ms, pos_mm, vel_mm_s, rel_area |
| color | voltage_mv, change_mv, delay_ms | voltage_mv, change_mv, delay_ms, pos_mm, vel_mm_s, rel_area |
| reseating | voltage_mv, change_mv, delay_ms | voltage_mv, change_mv, delay_ms, pos_mm, vel_mm_s, rel_area |
| foldover | voltage_mv, change_mv, delay_ms | voltage_mv, change_mv, delay_ms, pos_mm, vel_mm_s, rel_area |
| compound | voltage_mv, change_mv, delay_ms | voltage_mv, change_mv, delay_ms, pos_mm, vel_mm_s, rel_area |

## Calibration and independent confirmation

Development used 419310847327. Pilot work included 321903712. Early trials revealed high variability of a single reference-dependent QRS metric. The electrical change metric and the all-pair multiscale measure replaced the separate QRS and T scores. Two provisional evaluations on 66756570618347 and 225667189880415 both passed. Their most demanding electrical regimes had less than 15% margin. These two draws became calibration evidence. Seed 231854197453306 tested the first split by electrical load. All twelve binding margins passed. The easiest individual delay case had 28.26% margin. Tightening the delay cap from 1.695 to 1.68 ms gave a 14.92% worst delay margin on a further draw, 172089653619065. The final common delay limit is 1.685 ms. The voltage ceilings distinguish double outages or high burst probability from lower electrical loads. The two pooled voltage ceilings allow for the observed variation across draws. All other limits, oracle code and data law remained fixed during this calibration. The final verification used both preceding draws plus an independent confirmation seed 4769683975388 drawn after the last freeze. Each of the four suites ran twice. No future inputs or seed-dependent code enter the solution.

The table gives 100 × (1 − error/ceiling) for the pooled lock and the most demanding regime for each metric. The latter maximizes error divided by its applicable limit. High-load electrical ceilings apply to contact, reference and compound. All comparisons use unrounded numbers.

| Suite | Metric | Pooled error | Limit | Margin | Binding regime | Error | Limit | Margin |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Dev | voltage_mv | 0.0076726633 | 0.00965 | 20.49% | reseating | 0.0077511445 | 0.01 | 22.49% |
| Dev | change_mv | 0.008360936 | 0.0105 | 20.37% | reseating | 0.0087578517 | 0.0106 | 17.38% |
| Dev | delay_ms | 1.2924458 | 1.612 | 19.82% | color | 1.3733057 | 1.685 | 18.50% |
| Dev | pos_mm | 0.17640995 | 0.22 | 19.81% | compound | 0.18314962 | 0.2265 | 19.14% |
| Dev | vel_mm_s | 0.88614827 | 1.1 | 19.44% | compound | 0.91940884 | 1.14 | 19.35% |
| Dev | rel_area | 0.0066847762 | 0.00835 | 19.94% | compound | 0.006928935 | 0.00862 | 19.62% |
| Fresh | voltage_mv | 0.0078381662 | 0.00965 | 18.78% | reference | 0.0080609232 | 0.01015 | 20.58% |
| Fresh | change_mv | 0.0086827147 | 0.0105 | 17.31% | reseating | 0.0088365557 | 0.0106 | 16.64% |
| Fresh | delay_ms | 1.2905687 | 1.612 | 19.94% | color | 1.3597922 | 1.685 | 19.30% |
| Fresh | pos_mm | 0.17720708 | 0.22 | 19.45% | reseating | 0.18358624 | 0.2265 | 18.95% |
| Fresh | vel_mm_s | 0.88034692 | 1.1 | 19.97% | reseating | 0.90465014 | 1.14 | 20.64% |
| Fresh | rel_area | 0.0067220805 | 0.00835 | 19.50% | reseating | 0.0069419103 | 0.00862 | 19.47% |
| Unseen | voltage_mv | 0.007910431 | 0.00965 | 18.03% | color | 0.0082546961 | 0.01 | 17.45% |
| Unseen | change_mv | 0.0086037469 | 0.0105 | 18.06% | color | 0.0087852455 | 0.0106 | 17.12% |
| Unseen | delay_ms | 1.3112173 | 1.612 | 18.66% | color | 1.4293335 | 1.685 | 15.17% |
| Unseen | pos_mm | 0.17978419 | 0.22 | 18.28% | compound | 0.18475297 | 0.2265 | 18.43% |
| Unseen | vel_mm_s | 0.89855877 | 1.1 | 18.31% | reseating | 0.91835197 | 1.14 | 19.44% |
| Unseen | rel_area | 0.0068141754 | 0.00835 | 18.39% | compound | 0.0070101964 | 0.00862 | 18.68% |
| Confirm | voltage_mv | 0.007911727 | 0.00965 | 18.01% | reference | 0.0081750041 | 0.01015 | 19.46% |
| Confirm | change_mv | 0.0086815611 | 0.0105 | 17.32% | reseating | 0.0089524284 | 0.0106 | 15.54% |
| Confirm | delay_ms | 1.2978268 | 1.612 | 19.49% | color | 1.391324 | 1.685 | 17.43% |
| Confirm | pos_mm | 0.17891713 | 0.22 | 18.67% | compound | 0.18610138 | 0.2265 | 17.84% |
| Confirm | vel_mm_s | 0.89871534 | 1.1 | 18.30% | compound | 0.92055694 | 1.14 | 19.25% |
| Confirm | rel_area | 0.0067828563 | 0.00835 | 18.77% | compound | 0.007049851 | 0.00862 | 18.22% |

## Repeatability and resources

Each SHA-256 covers JSON with sorted keys for the pooled metrics, regime metrics and per-regime physical extrema. All eight final runs passed every check. The time factor uses 570 s divided by verifier elapsed time including shutdown. Memory sums three resident high-water marks, counting shared pages in each process.

| Run | Seconds | Factor | Peak sum MiB | Memory margin | SHA-256 |
|---|---:|---:|---:|---:|---|
| dev1 | 75.541 | 7.55× | 1730.28 | 19.89% | 182c76984064e03d4a5ae3bbef6ecc033acb4b246db8ef5703bd6e2b922b69e5 |
| dev2 | 81.825 | 6.97× | 1729.46 | 19.93% | 182c76984064e03d4a5ae3bbef6ecc033acb4b246db8ef5703bd6e2b922b69e5 |
| fresh1 | 73.477 | 7.76× | 1726.04 | 20.09% | 7dfc341ae7cd2e524a3761e90bcd2def2a57938aedcd31fd02ee01e8d31e8039 |
| fresh2 | 79.422 | 7.18× | 1729.67 | 19.92% | 7dfc341ae7cd2e524a3761e90bcd2def2a57938aedcd31fd02ee01e8d31e8039 |
| unseen1 | 75.378 | 7.56× | 1730.36 | 19.89% | 04b8b6a88fbe0bd54ff216cd89ed8d509b50878ec2b518d51a400fd948ba9462 |
| unseen2 | 66.546 | 8.57× | 1730.02 | 19.91% | 04b8b6a88fbe0bd54ff216cd89ed8d509b50878ec2b518d51a400fd948ba9462 |
| confirm1 | 73.960 | 7.71× | 1733.67 | 19.74% | 072a6eecd512d54110d120d18304af841e682cc164e33e4760c31bdfb8234748 |
| confirm2 | 82.594 | 6.90× | 1732.51 | 19.79% | 072a6eecd512d54110d120d18304af841e682cc164e33e4760c31bdfb8234748 |

## Reproduction

Build from the task environment with the tag `bmebench-a-bme-182-neurips-from-heartbeat-to-cardioch:r1`. The private verify wrapper accepts an output name, a control directory name or oracle or archive, and an optional seed. It uses a read-only test source copied into the container, with only MASTER_SEED substituted. The archive mode uses the Round 0 tests. The gate_checks script runs the four oracle pairs and six controls. Run `./verify gate_winner r0_winner` and `./verify r0_positive archive` for the paired previous submission. Use unique output names. The wrapper enforces automatic removal, two CPUs, all four thread settings, no networking, a four GiB cgroup and signal cleanup. The verifier sets single-thread BLAS and OpenMP for scoring. The public smoke contains only a single zero-state call. Run `python3 audit.py` and `python3 check.py --results` here to verify public hashes, operator identity, contract limits, repeat hashes, resources and controls. The solver and controls are private. PUBLIC-HANDOFF.md covers the eight public files.
