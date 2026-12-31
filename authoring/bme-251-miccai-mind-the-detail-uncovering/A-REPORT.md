# Role A report

## Scope and integration

A 96×128 complex knee slice, its registered prior, coil sensitivities, sampled columns and six uncertain reader boxes enter a longitudinal reconstruction problem. Four focal signal changes compete with complex receive drift, curved partial-volume profiles, noise and aliasing. The 12 strata cross coil count and sensitivity variation, line layout and density, detail orientation and width, signal strength, field and noise. Each stratum has 12 acquisitions. Each uses one warped anatomical template with fresh follow-up parameters. The independent seed also regenerates anatomy. Nothing is trained. This evaluates synthetic image recovery and controlled uncertainty, not diagnostic accuracy.

The official synthetic anatomy and receive ring are in tests/knee.py. The parent process generates noisy multicoil observations and retains the unobserved tissue truth. A separate worker receives acquisition arrays and imports the policy inside the fixed engine. Only method.py and the two hash-checked engine files are copied from the solver tree. The engine owns the reference, feature distances between magnitude patches, sequential differentiated updates, bounded perturbations, regularized normal equations, measured-line replacement, coil combination and the two final complex images. The grader independently recomputes forward residuals in NumPy. See PROVENANCE.md for the paper and exact source mapping.

The reference projects out a smooth complex nuisance field in hybrid space. A phase-constrained joint ridge estimate separates overlapping readouts before localizing changes. Damped analytic Gauss–Newton updates fit oriented profiles while removing the estimated field and other foci. Weak unresolved regions get a residual search. The policy adjusts local contrast from the corrected images and the engine's feature gradients. In an earlier calibration, a backprojection initializer placed two overlapping foci on the wrong sides of their boxes on seed 8837904. The ridge initialization resolved this failure in a targeted recheck. The final independent test uses a different seed.

The upstream model accepts alternate region encoders. We use manual proposals and explicit patch features with quantitative hidden contrast targets. This avoids the checkpoint and clinical training stack. The original detector and clinical endpoints are outside this task. CPU-only execution uses the authorized ARM64 imaging image, zero requested GPUs and no compose file. The blind task contains no author names. Keep the identifying copyright and permission notice in UPSTREAM-LICENSE with the private distribution.

## Container evidence

Harbor 0.28.0 parsed the config. Built the environment with the designated dev tag. The private run script uses disposable network-disabled containers, two CPUs, 3 GiB, and the required thread settings. The worker further restricts Torch and OpenBLAS to one thread. The development runs execute the installed solution and tests/test.sh. Independent runs invoke the same grade.py with the alternate seed. Time is the grader's elapsed wall time, including generation, worker and scoring. Peak memory comes from the container cgroup. The locked directory contains the final JSON logs. For development, test.sh also wrote the scalar reward to the Harbor log path.

| Run | Seed | Slices | Reward | Seconds | 600 s / elapsed | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| final-dev1 | 527039 | 144 | 1 | 79.97 | 7.50× | 0.955 |
| final-dev2 | 527039 | 144 | 1 | 74.72 | 8.03× | 0.949 |
| final-fresh1 | 921438088 | 144 | 1 | 88.42 | 6.79× | 0.954 |
| final-fresh2 | 921438088 | 144 | 1 | 66.58 | 9.01× | 0.956 |

The two runs on each seed agree exactly on the complete regime matrix, pooled losses and both safety maxima. Reward requires valid shapes, dtypes, finite values, locked engine integrity, all pooled and individual regime gates, and both individual-image safety checks. There is no partial credit. The one tiny public check exercises only the interface.

## Calibration

Headroom is 100 × (1 − measured / ceiling). Worst regime reports the largest fraction used across all 12 corresponding ceilings. Safety uses the largest raw value across 288 output images. All values used for grading are unrounded.

| Gate | Ceiling | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| mean Detail | 0.0975 | 0.0790143 | 18.96% | 0.0785373 | 19.45% |
| mean Edge | 0.1925 | 0.1560558 | 18.93% | 0.1562037 | 18.86% |
| mean Spill | 0.326 | 0.2652789 | 18.63% | 0.2620089 | 19.63% |
| mean Bracket | 0.022 | 0.0182048 | 17.25% | 0.0176938 | 19.57% |
| mean Residual | 0.178 | 0.1443760 | 18.89% | 0.1424572 | 19.97% |
| worst Detail | 1 | 0.8210767 | 17.89% | 0.7952298 | 20.48% |
| worst Edge | 1 | 0.8269998 | 17.30% | 0.8219601 | 17.80% |
| worst Spill | 1 | 0.8198932 | 18.01% | 0.7976221 | 20.24% |
| worst Bracket | 1 | 0.8068387 | 19.32% | 0.8209948 | 17.90% |
| worst Residual | 1 | 0.8158429 | 18.42% | 0.7919747 | 20.80% |
| peak Radius | 2.55 | 1.9989130 | 21.61% | 2.0684478 | 18.88% |
| peak Raw residual | 0.24 | 0.1943401 | 19.02% | 0.1934366 | 19.40% |

## Controls

Untouched code and the standalone two-penalty reconstruction receive identical grades. The independent entry point cannot feed the required engine and only the stock policy executes. The static control uses a regularized multicoil solve and fixed box gains. The strong control uses polynomial field elimination, phase-constrained local normal matrices, five alternating rounds of 44 accelerated Huber-TV and adaptive sparse updates, support screening and the same corrected-image contrast feedback as the oracle. Each ran against the full development suite in a clean container via test.sh.

| Control | Detail | Edge | Spill | Bracket | Residual | Failed regimes | ≥2 failed axes | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.7262558 | 0.8064395 | 0.6234395 | 0.9291365 | 0.1576063 | 12 | 12 | 0 |
| standalone_bypass | 0.7262558 | 0.8064395 | 0.6234395 | 0.9291365 | 0.1576063 | 12 | 12 | 0 |
| decoupled_or_static | 0.6974175 | 0.7973777 | 0.7194525 | 0.7826599 | 0.1357434 | 12 | 12 | 0 |
| strong_competent_baseline | 0.1208537 | 0.2279452 | 0.2644395 | 0.0849388 | 0.1445850 | 12 | 10 | 0 |

| Regime | Strong control failed ceilings |
|---|---|
| 1 | Bracket |
| 2 | Detail, Edge, Bracket |
| 3 | Bracket |
| 4 | Detail, Edge, Bracket |
| 5 | Detail, Edge, Bracket |
| 6 | Detail, Edge, Bracket |
| 7 | Detail, Bracket |
| 8 | Edge, Bracket |
| 9 | Detail, Edge, Bracket |
| 10 | Detail, Bracket |
| 11 | Detail, Bracket |
| 12 | Detail, Edge, Bracket |

These are mechanical controls. No blind frontier agent trial was run. The control logs contain all raw regime losses and safety peaks. The task is intended for independent Role B review.

## Extended load check

Before the final runs we used 24 acquisitions per stratum with the development seed and an independent calibration seed (97315816). The longer sweeps passed the quality gates but exceeded the 120 s target on the shared host. We reduced acquisitions per stratum uniformly before seeing those scores, retaining all twelve regimes. These logs used the original nominal bracket metric. The first 12 acquisitions in each stratum also served to check the impact of shortening the suite. The nominal bracket was sensitive to this change. We added a 10% normalized linear readout uncertainty budget so distorted regional structure counts against the bracket. The final independent runs have fresh anatomy and noise and use a new seed selected after freezing this rule.

| Log | Slices | Seconds | Reward |
|---|---:|---:|---:|
| extended-dev.log | 288 | 121.20 | 1 |
| extended-fresh.log | 288 | 140.44 | 1 |
| extended-strong.log | 288 | 200.81 | 0 |

## Final bounds audit

Both 144-slice suites passed with the initial limits. Their pooled results, including the independent seed, use unchanged ceilings. On the unseen set, the middle band's edge and robust bracket maxima used 88.57% and 87.13% of the original limits. To preserve a fair margin on the individual regime gates, those two ceilings moved from 0.245 and 0.0245 to 0.264 and 0.026. The inputs, scores, policy, all other thresholds and axes were frozen. The independent seed was unseen by the policy during development. These two per-regime limits use its measured headroom.

The raw full-precision regime matrices from both consecutive runs on each seed and all four controls were evaluated with the final acceptance function inside the final build (see regrade.txt). No reward changed. An additional end-to-end test.sh check with the final image is in locked/harbor-final.
That run took 71.30 s and peaked at 0.958 GiB.

## Independent holdout after the final bounds audit

Seed 680233113 was reserved until after all policy, case generation, metric and threshold changes. Two clean network-disabled containers ran solve.sh followed by grade.py on this seed. The complete 12×5 loss matrices and both safety maxima match exactly. No decisions about the benchmark were made using these results.

| Run | Reward | Seconds | Timeout multiple | Peak GiB |
|---|---:|---:|---:|---:|
| blind/holdout1 | 1 | 49.75 | 12.06× | 0.950 |
| blind/holdout2 | 1 | 54.01 | 11.11× | 0.956 |

| Gate | Value | Ceiling | Margin |
|---|---:|---:|---:|
| mean Detail | 0.0794944 | 0.0975 | 18.47% |
| mean Edge | 0.1574270 | 0.1925 | 18.22% |
| mean Spill | 0.2640233 | 0.326 | 19.01% |
| mean Bracket | 0.0174955 | 0.022 | 20.48% |
| mean Residual | 0.1440435 | 0.178 | 19.08% |
| worst Detail | 0.8255099 | 1 | 17.45% |
| worst Edge | 0.8325382 | 1 | 16.75% |
| worst Spill | 0.8177454 | 1 | 18.23% |
| worst Bracket | 0.7975558 | 1 | 20.24% |
| worst Residual | 0.8153376 | 1 | 18.47% |
| peak Radius | 2.0581967 | 2.55 | 19.29% |
| peak Raw residual | 0.2003518 | 0.24 | 16.52% |
