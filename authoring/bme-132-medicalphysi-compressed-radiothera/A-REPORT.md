# Adaptive photon dose repair, Round 4

## Scope and original verification

The Round 3 B report describes the active adaptive verifier. C’s older report describes a retired single-plan suite. I reproduced B’s failure on its eight frozen files with the archived solution in r4/old. The reward was 0.0 with 9 local passes. The three failing rows were 6 for Sensitivity and 8 and 9 for Target. The revised solution passes all twelve on those same files for reward 1.0. The original and release scorers produce identical measurements on the revised solution.

The controller solves a remaining-course convex quadratic program with positive-increment sweep constraints and iterative tangent cuts for organ exposure. It applies measured registration to the current command. For unknown later slots it reserves 8% of nominal output, so a tight final window prompts earlier delivery. It re-solves after observing the next transfer and the four dose ledgers. The terminal weight multiplier rose from 4 to 4.15. The last two failing Target errors fell from 0.02026726 and 0.01898850 to below 0.014 each, clearing 0.015385 with the original Target ceiling.

Calibration reconstructs the commissioning matrix once, fills missing scatter on the sparse support and builds separate scheduled field modes. The new fit takes three 180-iteration L-BFGS stages. Between stages it recomputes the preconditioners for both factor blocks and the CSR data. The measured volume-moment residual controls the next adjoint weight, with a separate increase in forward weights for high profile error. A remaining relative moment error above 0.00089 triggers 260 more iterations with stronger penalties on adjoint, profile and scheduled responses. If the normalized scheduled field residual exceeds 0.00055, up to 32 additional iterations raise the scheduled response weight by 30%. There is no case identifier, seed branch or future telemetry input.

## Limits and tradeoff

On the B suite, pooled and worst Sensitivity fell from 0.0007280754 and 0.0009382010 to 0.0006739698 and 0.0008866064. These meet the original limits with only 10.73% and 3.10% headroom. The original pooled Kernel margin is 13.57%. A more aggressive adjoint pilot (r4/probe2.json) reached 0.00063265 pooled Sensitivity but missed pooled Kernel at 0.01510535. The single-course probe with adjoint weight 11000 (r4/p3.log) still gave course 6 Sensitivity 0.00083755 and pushed Kernel to 0.018751. These are empirical tradeoffs, without an optimality claim.

I raised both Kernel and Sensitivity ceilings and the individual Fields ceiling. I tightened pooled Fields and Target and both Delivery ceilings. Individual Target and both Burden limits are unchanged. The release margins below use these recalibrated ceilings. All original physical limits, metric definitions, aggregation and cases remain intact. The independent strong solver is replayed alongside the four A controls. The public contract pins timing, the authoritative transfer, axes, row starts and ends, history updates, units, exact coverage comparisons and partial-volume ties.

## Physical execution and validation

The trusted parent runs the upstream strict threshold and seeded residual SVD. It fixes CSR support and passes only the three calibrated arrays to a separate planning process. Every fraction assigns registered intensity and the auxiliary product to the lifted upstream dose expression. A separate dense multiplication supplies true exposure and feedback. The source mapping and scope of the synthetic extensions are in PROVENANCE.md. This is a numerical phantom study without clinical validation.

Development uses B’s 831047 + i. A calibration pilot used 48923157 + 101 i. Stress (7003589 + 317 i) and Holdout (95733041 + 211 i) were first drawn after the initial calibration. Stress had 17.95% worst Fields margin. Holdout had only 13.01% worst Sensitivity margin at the provisional 0.00111 ceiling. The additional moment fit reduced that error from 0.000965573 to 0.000946066. A simultaneous profile refinement increased Delivery error on Stress and was dropped. Blind (18042413 + 271 i) was another validation draw before finalizing the limits. The Unseen draw (35291107 + 193 i) was first tested on the version with the extra moment fit. Confirm (68125439 + 229 i) was added after Unseen showed wider variation, keeping that version fixed. On Confirm the largest Delivery error was 0.000859891, leaving 11.35% of the provisional 0.00097 limit. The short scheduled response refinement lowered it to 0.000765322. I then tightened the two Delivery limits and allowed a small increase in the maximum Fields limit. Release (29104577 + 239 i) is the independent draw first tested after freezing the final code and limits. The other variants are retained as regression tests. All seed variants change only the random stream. They regenerate anatomy, primary and scatter influences, noise, windows and transfers in the same six families. Generalization beyond this generator is untested.

Each suite was run twice with exact equality checks on complete case records and pooled values. Docker uses the authorized CPU image, two CPUs, disabled networking, single-thread numerical libraries and a 3 GiB memory cap. Harbor uses the prescribed 4096 MB container and sampled 3 GiB budget.

## Comparison on the frozen B suite

| Axis | Statistic | Original limit | Before | Repaired | Original margin |
|---|---|---:|---:|---:|---:|
| Kernel | Mean | 0.0151 | 0.01191870163 | 0.01305059738 | 13.57% |
| Kernel | Maximum | 0.0182 | 0.01326131117 | 0.01503247724 | 17.40% |
| Fields | Mean | 0.00223 | 0.001712611552 | 0.001657078644 | 25.69% |
| Fields | Maximum | 0.00246 | 0.001925794807 | 0.001967071431 | 20.04% |
| Sensitivity | Mean | 0.000755 | 0.0007280753799 | 0.0006739698389 | 10.73% |
| Sensitivity | Maximum | 0.000915 | 0.0009382009709 | 0.0008866064275 | 3.10% |
| Delivery | Mean | 0.00089 | 0.0006413423613 | 0.0005802001258 | 34.81% |
| Delivery | Maximum | 0.00111 | 0.0007762847102 | 0.0007047514546 | 36.51% |
| Target | Mean | 0.0159 | 0.01178175553 | 0.01070432779 | 32.68% |
| Target | Maximum | 0.0181 | 0.02026725694 | 0.01397671 | 22.78% |
| Burden | Mean | 0.548 | 0.4470672224 | 0.4480580869 | 18.24% |
| Burden | Maximum | 0.555 | 0.4525501131 | 0.4527540341 | 18.42% |

## Repaired rows on the original scorer

| Case | Metric | Before | After |
|---|---|---:|---:|
| 6 | Sensitivity | 0.000938200970909 | 0.000886606427544 |
| 8 | Target | 0.0202672569423 | 0.0139767099981 |
| 9 | Target | 0.0189885033843 | 0.0139035732059 |

## Harbor 0.28.0

| Agent | Reward | Internal seconds | Sampled RSS bytes |
|---|---:|---:|---:|
| oracle | 1.0 | 35.322 | 343777280 |
| nop | 0.0 | 5.090 | 283734016 |

## Docker receipts

| Run | Reward | Pass / fail | Docker seconds | Cgroup peak bytes | Sampled RSS bytes |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 12 / 0 | 42.417 | 231899136 | 345055232 |
| dev2 | 1.0 | 12 / 0 | 43.614 | 232656896 | 345464832 |
| unseen1 | 1.0 | 12 / 0 | 50.665 | 227553280 | 340459520 |
| unseen2 | 1.0 | 12 / 0 | 52.060 | 224899072 | 338018304 |
| confirm1 | 1.0 | 12 / 0 | 40.010 | 228192256 | 341176320 |
| confirm2 | 1.0 | 12 / 0 | 39.989 | 226705408 | 339443712 |
| release1 | 1.0 | 12 / 0 | 42.154 | 226557952 | 339472384 |
| release2 | 1.0 | 12 / 0 | 44.557 | 233299968 | 346361856 |
| blind1 | 1.0 | 12 / 0 | 37.990 | 233250816 | 345821184 |
| blind2 | 1.0 | 12 / 0 | 40.369 | 227549184 | 340377600 |
| holdout1 | 1.0 | 12 / 0 | 39.181 | 231800832 | 344543232 |
| holdout2 | 1.0 | 12 / 0 | 47.127 | 233279488 | 345853952 |
| stress1 | 1.0 | 12 / 0 | 38.801 | 227581952 | 340455424 |
| stress2 | 1.0 | 12 / 0 | 40.149 | 232382464 | 345255936 |
| original | 1.0 | 12 / 0 | 46.627 | 226836480 | 339480576 |
| nop | 0.0 | 0 / 12 | 9.033 | 182878208 | 280338432 |
| standalone_bypass | 0.0 | 0 / 12 | 9.476 | 183324672 | 281231360 |
| decoupled_or_static | 0.0 | 7 / 5 | 24.058 | 305127424 | 417718272 |
| strong_competent_baseline | 0.0 | 0 / 12 | 14.468 | 194088960 | 298201088 |
| b_joint | 0.0 | 0 / 12 | 28.438 | 250896384 | 361209856 |

The slowest full oracle Docker run leaves 11.53× outer and 10.53× internal timeout coverage. Aggregate RSS sampled at 100 ms may miss short peaks. The cgroup high-water mark is a separate check.

## Measurements

Each cell gives the value followed by 100 × (1 − value / limit). The maximum is over the six family maxima. Comparisons use unrounded values.

| Axis | Statistic | Ceiling | Dev | Release | Unseen | Confirm | Blind | Holdout | Stress |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kernel | Mean | 0.0163 | 0.0130505974 (19.93%) | 0.0130196557 (20.12%) | 0.0129056484 (20.82%) | 0.0130110851 (20.18%) | 0.0128351861 (21.26%) | 0.0131654499 (19.23%) | 0.0129938535 (20.28%) |
| Kernel | Maximum | 0.0193 | 0.0150324772 (22.11%) | 0.0153609129 (20.41%) | 0.015047022 (22.04%) | 0.0153936892 (20.24%) | 0.0149569132 (22.50%) | 0.0154011197 (20.20%) | 0.0154343172 (20.03%) |
| Fields | Mean | 0.00208 | 0.00165707864 (20.33%) | 0.00163498304 (21.40%) | 0.00163331013 (21.48%) | 0.00164681755 (20.83%) | 0.00162062114 (22.09%) | 0.00163644661 (21.32%) | 0.00164575506 (20.88%) |
| Fields | Maximum | 0.0025 | 0.00196707143 (21.32%) | 0.00196075398 (21.57%) | 0.00196274054 (21.49%) | 0.00194712265 (22.12%) | 0.00190205971 (23.92%) | 0.00203205121 (18.72%) | 0.00203794427 (18.48%) |
| Sensitivity | Mean | 0.00084 | 0.000673969839 (19.77%) | 0.00064728971 (22.94%) | 0.000651462462 (22.44%) | 0.000660282858 (21.39%) | 0.00065146085 (22.45%) | 0.000677921154 (19.30%) | 0.000655801561 (21.93%) |
| Sensitivity | Maximum | 0.001155 | 0.000886606428 (23.24%) | 0.000903672018 (21.76%) | 0.000848462781 (26.54%) | 0.000878961076 (23.90%) | 0.00088204139 (23.63%) | 0.000946066041 (18.09%) | 0.000886918103 (23.21%) |
| Delivery | Mean | 0.00074 | 0.000580200126 (21.59%) | 0.000608384026 (17.79%) | 0.000589093574 (20.39%) | 0.00058949375 (20.34%) | 0.000579851378 (21.64%) | 0.00057637539 (22.11%) | 0.000576583654 (22.08%) |
| Delivery | Maximum | 0.00092 | 0.000704751455 (23.40%) | 0.00067688695 (26.43%) | 0.000693974626 (24.57%) | 0.000765322454 (16.81%) | 0.000689776655 (25.02%) | 0.000699826498 (23.93%) | 0.000708067286 (23.04%) |
| Target | Mean | 0.0134 | 0.0107043278 (20.12%) | 0.0108998576 (18.66%) | 0.0109557784 (18.24%) | 0.0107109695 (20.07%) | 0.0108689743 (18.89%) | 0.0108911207 (18.72%) | 0.0108529301 (19.01%) |
| Target | Maximum | 0.0181 | 0.01397671 (22.78%) | 0.0144507146 (20.16%) | 0.015230333 (15.85%) | 0.0144048904 (20.41%) | 0.0143153604 (20.91%) | 0.0142600093 (21.22%) | 0.0139934312 (22.69%) |
| Burden | Mean | 0.548 | 0.448058087 (18.24%) | 0.447155095 (18.40%) | 0.447275337 (18.38%) | 0.447839193 (18.28%) | 0.44743216 (18.35%) | 0.447582441 (18.32%) | 0.447544623 (18.33%) |
| Burden | Maximum | 0.555 | 0.452754034 (18.42%) | 0.451438376 (18.66%) | 0.452382131 (18.49%) | 0.452656903 (18.44%) | 0.452891092 (18.40%) | 0.453516999 (18.29%) | 0.451242464 (18.70%) |

## Margin ranges

The table reports the number of axes whose mean and maximum both leave 18% to 24% headroom. The range covers all twelve comparisons per suite.

| Suite | Minimum | Maximum | Axes in preferred band |
|---|---:|---:|---:|
| dev1 | 18.24% | 23.40% | 6 / 6 |
| release1 | 17.79% | 26.43% | 5 / 6 |
| unseen1 | 15.85% | 26.54% | 3 / 6 |
| confirm1 | 16.81% | 23.90% | 5 / 6 |
| blind1 | 18.35% | 25.02% | 5 / 6 |
| holdout1 | 18.09% | 23.93% | 6 / 6 |
| stress1 | 18.33% | 23.21% | 6 / 6 |

## Controls and physical checks

All 12 courses in every oracle run passed command bounds and positivity, sweep, model nonnegativity, both paths’ fraction peaks, voxel maxima, weighted organ means and hottest-volume exposures, full-dose positivity and target count and floor checks. These hard feasibility conditions carry no percentage margin. The verifier records violations by name.

The untouched starter and separate dense bypass leave the invoked methods unchanged. The static solver ignores live telemetry. The projected baseline performs masked completion and projected refitting followed by feedback planning. The fifth control replays B’s independent joint L-BFGS and receding constrained planner. Its engine files match the private reference.

| Control | Pooled Sensitivity | Pooled Delivery | Courses over both individual ceilings | Families over both | Other local failures |
|---|---:|---:|---:|---:|---|
| nop | 0.012717328293905409 | undefined | 0 | 0 | Delivery denominator, Fields, Kernel, Target, command, coverage, minimum, zero dose |
| standalone_bypass | 0.012717328293905409 | undefined | 0 | 0 | Delivery denominator, Fields, Kernel, Target, command, coverage, minimum, zero dose |
| decoupled_or_static | 0.0010570371578820176 | 0.0004709621051723217 | 0 | 0 | Target |
| strong_competent_baseline | 0.001566037389132938 | 0.0016346444697510033 | 12 | 6 | Target |
| b_joint | 0.0010931980242412786 | 0.0012509155425264463 | 4 | 4 | None |

## Reproduction

Run `bash reproduce-r4.sh` here. The r4/final directory contains final Docker receipts, the image ID and native Harbor jobs. The parent directory holds the original scoring module, seed variants and pilot results. Native trial results match the Docker case rows. Both trial exceptions are null. The native runs use separate job directories to preserve B’s evidence.
