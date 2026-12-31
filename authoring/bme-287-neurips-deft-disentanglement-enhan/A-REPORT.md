# Role A hardening report for Round 1

## Decision

Round 1 is ready for independent Role B review. The installed reference adapter and all five controls were run on ARM64 in offline Docker containers using two CPUs, two threads per requested library, 4 GiB container memory and a 3072 MiB combined peak RSS ceiling. The shipped verifier uses the frozen decoder in a separate process. Role B and C reports already in this folder describe Round 0. They are historical evidence.

## Round 0 reproduction

I read the prior blind report before editing. The task matched the archived tree apart from the archive's administrative files. The winner was reconstructed by replaying the six writes from Harbor trial RXGofUz. The step 43 listing matched the intermediate file byte for byte. After the final step 45 patch the recovered adapter passed the archived Docker verifier 24/24. Its five across-cohort means rounded to six places were 0.065321, 0.017051, 0.039887, 0.059803 and 0.033123, matching the original run. See a-controls/r0_winner, r1/reconstruct, results/r1/winner-checksums.txt and results/r1/archive.

## What changed

The integrated method, inputs, output ranges, prefix, frozen deployment path, chronological recurrence and minimal smoke batch remain compatible. See architecture.md for the inference problem and PROVENANCE.md for the pinned upstream source. The previous assumptions of unit geometric mean and a fixed spatial mixing direction fail with conductive bridges and independent gain steps. Probe measurements carry noise and can be missing. The shared reference and sparse post-gain motion occupy the same bands as the target. The cohort filter program acts on the sources only. Calibration subjects and query subjects are disjoint.

The 12 independent sessions contain 80 calibration and 320 query subjects each. The four conditions stress conductive bridging, contact motion, spatial overlap and fast low-signal responses respectively. There are 4,800 trials per run. No patient recordings or external model downloads are used. CPU time and memory are bounded. The full trial is available offline.

The new quiet-window test measures false excursions in weak active coordinates. Increasing shrinkage can help this metric and hurt suppression. Temporal smoothing and spatial pooling trade change fidelity and hemispheric contrast against noise. Style error affects both baseline and the amplitude of the recovered content. The six pooled RMS values combine scalar errors across sessions before the square root. The other 24 values take the worst individual session in each regime separately for each error. The scalar masks are strict and ceiling comparisons use full precision. Margin (%) = 100 × (1 − error / ceiling).

The installation was also exercised with forward hooks. All four layers executed once and each dynamic layer selected transitions 16 times. Changing only the removal gate logits from 6 to −20 raised suppression RMS from 0.08767 to 0.40218 and reconstruction RMS from 0.04718 to 0.34507. Independent numerical checks covered the contact graph, pilot orthogonality, source RMS and all six residual calculations. See results/r1/final-physics.log. On the first wet session, shrinking active deviations toward the prior by 20% improved quiet RMS from 0.03970 to 0.03203 but worsened suppression from 0.08767 to 0.14970. In the first rapid session, moving 20% of the grid weight to each neighboring window raised change error from 0.06027 to 0.08737. Both interventions held the prior, log precision and decoder fixed.

## Docker controls

The upgraded baseline uses the same changing bridge inference, matched telemetry, common-reference regression, high-leverage burst trimming, calibration correction, population covariance, robust rest fit and decoder compensation as the reference. It treats the measured gains as fixed in the source inversion. Its variance model allows greater uncertainty. The reference also updates gains using cortical and nuisance residuals jointly. The decoupled control is the prior Role A oracle with smooth reciprocal gains. The standalone control places the entire working estimator outside the adapter, leaving the installed entry point untouched. The nop leaves the whole starter untouched.

| Adapter | Reward | Checks | Failed sessions | Failed regimes | Prepare s | Verifier wall s |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 26/26 | 0/12 | 0/4 | 7.95 | 29 |
| r0_winner | 0.0 | 8/26 | 12/12 | 4/4 | 139.171 | 165 |
| strong_competent_baseline | 0.0 | 8/26 | 12/12 | 4/4 | 7.224 | 34 |
| decoupled_or_static | 0.0 | 8/21 | 12/12 | 4/4 | 8.825 | 32 |
| standalone_bypass | 0.0 | 9/26 | 12/12 | 4/4 | 0.001 | 22 |
| nop | 0.0 | 9/26 | 12/12 | 4/4 | 0.001 | 19 |

A physical bound failure skips continuous scoring of that session. Incomplete scores fail the pooling check. The controls all completed the 12 calls, passed integrity and resource checks and failed on the decoded outputs. The previous Role A estimator also crossed the physical resting-profile bound in two sessions.

| Pooled RMS | Ceiling | Oracle | Prior winner | Upgraded baseline |
|---|---:|---:|---:|---:|
| suppression | 0.1116 | 0.089493 | 0.490014 | 0.138658 |
| subject | 0.0316 | 0.026029 | 1.277481 | 0.047372 |
| change | 0.0632 | 0.051183 | 0.267643 | 0.068407 |
| lateralization | 0.0898 | 0.072349 | 0.481751 | 0.101971 |
| reconstruction | 0.0583 | 0.047243 | 1.217935 | 0.074521 |
| quiet | 0.0482 | 0.039512 | 0.336246 | 0.049026 |

## Calibration and validation

I used the development suite starting at seed 391853 and two additional development sweeps starting at 653712 and 874183. During development I found that a missed motion burst could move all six log amplitudes at once. The reference now bounds the influence of large positive innovations before conditioning the joint posterior. Opposed instrument tilt levels keep the average acquisition difficulty more uniform.

The initial stress run at 62048371 scored 1.0 but margins ranged from 13.5% to 26.1%. I included it in development when recomputing ceilings. At 92731058 the adapter again scored 1.0 and rapid subject headroom was 12.2%. I increased that ceiling from 0.0349 to 0.0362. Both runs are regression data. All oracle weights and code were fixed before these two runs.

The final development suite uses 391853 and the unseen suite uses 48031637. Each suite regenerates all data including filter programs and calibration subjects. The validation driver changes only the cohort specifications by seed and log destination. It calls the same verifier main function. Every cohort result matched exactly on independent repeats. The last session also passed fresh-process replay inside every run. Headroom refers to the six pooled and 24 worst-session tests. The numbers are measured on these suites and do not guarantee the same margins for every possible random draw.

| Scope | Error | Limit | Development RMS | Margin | Validation RMS | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | suppression | 0.1116 | 0.089493 | 19.81% | 0.091621 | 17.90% |
| pooled | subject | 0.0316 | 0.026029 | 17.63% | 0.025684 | 18.72% |
| pooled | change | 0.0632 | 0.051183 | 19.01% | 0.051448 | 18.59% |
| pooled | lateralization | 0.0898 | 0.072349 | 19.43% | 0.073248 | 18.43% |
| pooled | reconstruction | 0.0583 | 0.047243 | 18.97% | 0.047390 | 18.71% |
| pooled | quiet | 0.0482 | 0.039512 | 18.03% | 0.038982 | 19.12% |
| wet | suppression | 0.1104 | 0.088428 | 19.90% | 0.090118 | 18.37% |
| wet | subject | 0.0335 | 0.027201 | 18.80% | 0.026648 | 20.45% |
| wet | change | 0.0607 | 0.049787 | 17.98% | 0.049875 | 17.83% |
| wet | lateralization | 0.0916 | 0.073452 | 19.81% | 0.074446 | 18.73% |
| wet | reconstruction | 0.0588 | 0.048151 | 18.11% | 0.048397 | 17.69% |
| wet | quiet | 0.0493 | 0.041012 | 16.81% | 0.041229 | 16.37% |
| motion | suppression | 0.1056 | 0.086330 | 18.25% | 0.088006 | 16.66% |
| motion | subject | 0.0316 | 0.025601 | 18.98% | 0.024826 | 21.44% |
| motion | change | 0.0584 | 0.048424 | 17.08% | 0.047197 | 19.18% |
| motion | lateralization | 0.0847 | 0.068108 | 19.59% | 0.071833 | 15.19% |
| motion | reconstruction | 0.0560 | 0.046269 | 17.38% | 0.044977 | 19.68% |
| motion | quiet | 0.0471 | 0.038234 | 18.82% | 0.038597 | 18.05% |
| overlap | suppression | 0.1047 | 0.079984 | 23.61% | 0.084114 | 19.66% |
| overlap | subject | 0.0310 | 0.024318 | 21.56% | 0.025213 | 18.67% |
| overlap | change | 0.0580 | 0.046761 | 19.38% | 0.047350 | 18.36% |
| overlap | lateralization | 0.0841 | 0.066285 | 21.18% | 0.067848 | 19.32% |
| overlap | reconstruction | 0.0558 | 0.044361 | 20.50% | 0.045785 | 17.95% |
| overlap | quiet | 0.0469 | 0.038356 | 18.22% | 0.037150 | 20.79% |
| rapid | suppression | 0.1361 | 0.107924 | 20.70% | 0.110589 | 18.74% |
| rapid | subject | 0.0362 | 0.029510 | 18.48% | 0.030362 | 16.13% |
| rapid | change | 0.0776 | 0.063252 | 18.49% | 0.062458 | 19.51% |
| rapid | lateralization | 0.1051 | 0.086441 | 17.75% | 0.085766 | 18.40% |
| rapid | reconstruction | 0.0660 | 0.053428 | 19.05% | 0.054706 | 17.11% |
| rapid | quiet | 0.0528 | 0.043154 | 18.27% | 0.041931 | 20.58% |

## Runtime and repeatability

| Run | Checks | Reward | Prepare s | Verify s | Min margin | Max margin |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 26/26 | 1.0 | 7.950 | 29.000 | 16.81% | 23.61% |
| repeat/391853 | 26/26 | 1.0 | 7.735 | 26.337 | 16.81% | 23.61% |
| fresh/48031637 | 26/26 | 1.0 | 7.853 | 24.807 | 15.19% | 21.44% |
| repeat/48031637 | 26/26 | 1.0 | 9.302 | 28.694 | 15.19% | 21.44% |

The slowest oracle preparation used 9.302 of 240 s (25.8×). The slowest measured verification used 29.000 of 600 s (20.7×). Wall measurements for tests/test.sh include interpreter startup and use integer seconds. The seed driver times the verification function within its interpreter. Combined peak RSS was at most 2198.2 MiB. These are manual Docker measurements. No new Harbor leaderboard trial was conducted.

## Reproducibility and scope

From this private directory run r1/build, then r1/recheck. The run wrapper uses ephemeral sql-prefixed containers with network disabled, a two-CPU quota, four two-thread environment pins, memory and swap limits, and an exit trap. Tests, solution and controls are mounted read-only. The tag is bmebench-a-bme-287-neurips-deft-disentanglement-enhan:r1. Remove that exact tag after reproduction.

Results are under results/r1. The five control folders and the four run folders in the table are authoritative. Earlier pilot, design, training and regression directories contain intermediate settings. Frozen file hashes and image identity are in frozen.sha256 and image.txt. The public manifest is PUBLIC-HANDOFF.md. The audit compared the classes and MIT notice against the pinned checkout, parsed the Harbor configuration, checked syntax and searched for identifying strings. The public smoke is unchanged and contains only random arrays and interface assertions. No private trajectory, regime generator, control or estimator enters the public image.
