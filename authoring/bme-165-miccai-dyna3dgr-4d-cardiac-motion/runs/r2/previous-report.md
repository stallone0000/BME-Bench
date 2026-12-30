# Round 1 engineering and verification report

## What changed

The target remains a single offline myocardial inverse problem on the ARM64 imaging base, using two CPUs and no GPU. The pinned release and paper mapping are in PROVENANCE.md. The ED scaffold, normalized control response, full anisotropic physical Gaussian sum, native record gradients and patient-specific 4D fit remain on the critical path. Retained the upstream component license. The extensions below are synthetic phantom physics. There is no patient cohort, claimed clinical threshold or live agent difficulty result for this round.

The displacement gradient now rotates, shears and changes the volume of every element. The intrinsic log-shape field conserves volume at every node. A Jacobian-dependent peak preserves the untruncated equilibrium integral. The orientation and volume gate runs at the seven samples and at three interior fractions of every interval. The guard applies at the sampled centers only. A spatially selective pulse at the moving center alters all later readouts through relaxation, even after a missing slice. A time-dependent slice profile precedes exposure, and the interleaved receive gain can jump between frames. The reconstruction target removes all these acquisition effects. Shape, displacement, density and temporal errors can no longer compensate for one another by fitting the measured intensities alone.

The task tree includes the adapted verifier so the old grader cannot silently score the new interface. It keeps the reviewed native proxy, including custom symbol access. It adds independent equilibrium records, changed truth and acquisition, a zero-peak and asymmetric probe, intrinsic product and path checks and separate pooled and worst-regime gates. The public smoke only exercises a tiny static signature. The handoff contains the public checksums. Prior B and C reports and Harbor receipts refer to Round 0.

## Recovery and discrimination

The valid second trial had no final workspace export. Replayed the recorded source edits, verified both final byte counts, then ran the two unchanged files against the archived tests. The archived reward was reproduced at 1.0 and all 60 per-sequence and five pooled scalar results were identical. The winning solver still passed all four native checks, including 168 fitted frames. The recovered source hashes in runs/r1/original/sources and runs/r1/r0_winner/sources match. The test counted 7,840 render and 2,856 custom calls in the winning Gauss–Newton fit. It required no backward calls during fitting. Its failure is measurable even when ignoring the new isochoric invariant.

| Control | Distal loss | Gain jump | Oblique delay | Slab loss | Pooled failures | Reward |
| --- | --- | --- | --- | --- | --- | --- |
| r0_winner | 5 | 5 | 5 | 5 | 5 | 0.0 |
| strong_competent_baseline | 5 | 5 | 5 | 5 | 5 | 0.0 |
| adaptive_joint | 4 | 4 | 1 | 4 | 4 | 0.0 |
| decoupled_or_static | 5 | 5 | 5 | 5 | 5 | 0.0 |
| standalone_bypass | 5 | 5 | 5 | 5 | 5 | 0.0 |
| nop | 5 | 5 | 5 | 5 | 5 | 0.0 |

Entries count failed axes out of five. All controls completed inference. The static-shape control fits motion and drift with the correct acquisition physics while holding ED calibration and unit shape. The standalone control uses smoothed subvoxel FFT correlation with a repaired native kernel available but unused inside the fit. The no-op leaves the workspace untouched.

The strong control differentiates the complete recurrent measurement model, including spatial derivatives, isochoric log scales, conserved amplitude, drift, profile and exposure. It uses response whitening, a spatial kernel prior, time-normalized acceleration, bounded contrast, pseudo-Huber continuation, two ghost corrections and up to 252 L-BFGS-B iterations. The extra adaptive joint control estimates a temporal subspace after bulk removal. Both share the repaired adjoint. Neither uses truth or a case lookup.

| Pooled errors | tracking_mm | width | volume_ratio | reconstruction | velocity_mm_s |
| --- | --- | --- | --- | --- | --- |
| r0_winner | 0.8538246 | 0.1142725 | 0.04793496 | 0.08584621 | 8.930891 |
| strong_competent_baseline | 0.04814901 | 0.003583721 | 0.002606981 | 0.001551334 | 0.4282356 |
| adaptive_joint | 0.0378585 | 0.002810002 | 0.001939597 | 0.001248437 | 0.3188375 |
| decoupled_or_static | 0.822748 | 0.108969 | 0.04565713 | 0.04542632 | 8.978035 |
| standalone_bypass | 2.535391 | 0.108969 | 0.142779 | 0.08578832 | 9.079461 |
| nop | 3.530571 | 0.108969 | 0.142779 | 0.1069622 | 10.31098 |

## Oracle and numerical audit

The oracle begins with full spatiotemporal estimation and then fits separate pairs of temporal modes for motion and intrinsic strain. The secondary modes start from a delayed interpolant of the fitted cycle. Both modes and their spatial coefficients are optimized with free bulk translation and anatomical regularization in wall coordinates. The fit uses analytic reverse propagation through recovery, density and precision and the exact adjoint of the two acquisition operators. The compiled native renderer and gradient run inside the optimization. An iterated estimate of shifted replicas and a bounded final loss reduce corruption bias. The reference uses only supplied inputs.

All four paired oracle runs and the additional concurrent validation passed 38 checks each. The worker's repeat had zero discrepancy. Across separate containers, the entire sequence and group metric vectors, determinant ranges, native discrepancy maxima and decisions agreed exactly for each seed. J ranged from 0.7287570 to 1.0000000. Maximum intrinsic product error was 3.33e-16. The largest fitted native error divided by its allowed error was 5.2e-07. The independent derivative audit in runs/r1/differential.log tested ten directions before and after the parameter reduction, with maximum absolute error below 4.4e-8 and mass discrepancy below 4e-14 excluding the common Gaussian constant.

## Continuous gates

The 24 independent cases span two myocardial layouts and four regimes with six variants each. Distal dropout, interleaved gain reversal with heavy mixing, oblique asymmetric response with regional delay and contiguous slab loss stress different parts of the inverse. All include noise, impulses, block loss, ghosts and varied tilt and timing. For each axis compare the arithmetic mean of the sequence RMS errors and the largest within-regime RMS of Q-weighted sequence errors across the four regimes with separate absolute limits. No normalization by oracle output or hidden per-case thresholds. Headroom is 100 times one minus error divided by ceiling. Each non-maximal regime is also subject to that same worst-case cap. The binding margins span 15.589% to 23.350%.

| Axis | Gate | Ceiling | Dev | Dev margin | Validation | Validation margin |
| --- | --- | --- | --- | --- | --- | --- |
| tracking_mm | pooled | 0.03225 | 0.02581895 | 19.941% | 0.02590442 | 19.676% |
| tracking_mm | worst_regime | 0.0185 | 0.01482022 | 19.891% | 0.0147287 | 20.385% |
| width | pooled | 0.00287 | 0.002293314 | 20.094% | 0.002420387 | 15.666% |
| width | worst_regime | 0.00168 | 0.001327892 | 20.959% | 0.001418108 | 15.589% |
| volume_ratio | pooled | 0.00162 | 0.001291292 | 20.291% | 0.001278733 | 21.066% |
| volume_ratio | worst_regime | 0.00098 | 0.0007734216 | 21.079% | 0.0007511694 | 23.350% |
| reconstruction | pooled | 0.00119 | 0.0009628283 | 19.090% | 0.000963834 | 19.006% |
| reconstruction | worst_regime | 0.00068 | 0.0005514019 | 18.911% | 0.0005452996 | 19.809% |
| velocity_mm_s | pooled | 0.247 | 0.1993214 | 19.303% | 0.1993012 | 19.311% |
| velocity_mm_s | worst_regime | 0.144 | 0.1160699 | 19.396% | 0.1200978 | 16.599% |

| Suite | Q-weighted regime RMS | tracking_mm | width | volume_ratio | reconstruction | velocity_mm_s |
| --- | --- | --- | --- | --- | --- | --- |
| dev1 | distal_loss | 0.01482022 | 0.001227025 | 0.0006861592 | 0.0005514019 | 0.1104872 |
| dev1 | interleave_jump | 0.01400026 | 0.001327892 | 0.0007255784 | 0.0005353535 | 0.1160699 |
| dev1 | oblique_delay | 0.01395406 | 0.00123861 | 0.0007734216 | 0.0004935893 | 0.1052755 |
| dev1 | slab_loss | 0.01443515 | 0.001297451 | 0.0006764702 | 0.0005456234 | 0.112421 |
| fresh1 | distal_loss | 0.01470906 | 0.001418108 | 0.0007511694 | 0.0005452996 | 0.1050953 |
| fresh1 | interleave_jump | 0.01416117 | 0.00130106 | 0.0006819977 | 0.0005271078 | 0.1200978 |
| fresh1 | oblique_delay | 0.0147287 | 0.001244343 | 0.0007445454 | 0.0005116529 | 0.1072094 |
| fresh1 | slab_loss | 0.01396886 | 0.001407352 | 0.0006720746 | 0.0005442708 | 0.1079853 |

## Execution receipts

| Run | Reward | Verifier s | 1200 s / wall | Worker MiB | Fit native calls |
| --- | --- | --- | --- | --- | --- |
| original | 1.0 | 132.118 | 9.08 | 354.76 | 2751 |
| dev1 | 1.0 | 278.458 | 4.31 | 92.75 | 123858 |
| dev2 | 1.0 | 252.246 | 4.76 | 92.63 | 123858 |
| fresh1 | 1.0 | 292.27 | 4.11 | 92.99 | 135520 |
| fresh2 | 1.0 | 194.126 | 6.18 | 92.79 | 135520 |
| concurrent_validation | 1.0 | 300.77 | 3.99 | 92.75 | 135520 |
| r0_winner | 0.0 | 359.03 | 3.34 | 348.77 | 10696 |
| strong_competent_baseline | 0.0 | 266.439 | 4.5 | 88.96 | 124278 |
| adaptive_joint | 0.0 | 191.305 | 6.27 | 88.87 | 85218 |
| decoupled_or_static | 0.0 | 295.277 | 4.06 | 89.3 | 150598 |
| standalone_bypass | 0.0 | 4.27 | 281.03 | 84.43 | 0 |
| nop | 0.0 | 2.897 | 414.22 | 84.27 | 0 |

The original replay used the archived 600 s grader. Its multiplier in the table uses the new allocation only for comparison. The slowest of the two development and two validation timings took 292.270 s, giving 4.11× headroom. Each run used a separate offline Docker container with --rm, two CPU slots and 4096 MiB, on the ARM64 imaging base. Validation used the exact same verifier with only the root seed changed. The numerical worker ran without privileges and had its own 1140 s deadline and 3072 MiB RSS bound. Wall times include compilation and independent evaluation. The elapsed times are specific to this shared host. In addition, the second fully concurrent validation run (runs/r1/concurrent_validation) scored 1.0 with exactly matching results but took 300.770 s wall time (166.608 CPU s). This is 3.990×, 0.770 s outside the 4× timing target, with the control and oracle containers contending for the same CPU set. The fresh2 timing in the table is a separate rerun of the identical verifier, seed and solution launched after that batch of oracle jobs completed. The 4× timing is demonstrated on both suites, with no guarantee under arbitrary host contention.

The development root was 630455 with 880604 as an additional calibration root. Initial unweighted development and validation runs under runs/r1/initial passed twice each. The first held-out root 3055383592 had excess worst-regime reconstruction, velocity and shape headroom (27.9%, 27.4%, 24.9%). It was retired as calibration data. The final worst-regime guard incorporates the root mean squared norm Q of each measured row of the composite temporal and through-plane operator, with invalid rows zero. Information-rich acquisitions consequently have lower allowable absolute errors. This extends the old exposure quality concept to the actual forward model. The pool uses raw errors. The fitting code and per-sequence phantom generation remained frozen throughout gate calibration. The next root 3529009634 also scored 1.0 twice. Its worst-regime tracking and shape margins were 24.5% and 13.8% (runs/r1/profile). It was assigned to calibration and the Q-weighted tracking and shape ceilings were revised from 0.01885 and 0.00170 to 0.01850 and 0.00174. All other limits and formulas remained fixed in this step. The third held-out root 1003578532 scored 1.0 twice but the small slab-loss cohort had 11.9% Jacobian and 14.6% tracking margins. All three provisional validation roots are documented as calibration data, excluded from the definitive validation suite. The earlier run sets are in initial, profile and single under runs/r1. In the superseded profile round, a host launcher edit caused shell errors after the container results had already been written. The final verification uses fresh runs of the fixed launcher.

The final test doubles the number of subjects in every regime to six, with two panels of three. The development roots are 630455 and 880604. This reduces sensitivity to individual anatomy, especially in the volume-ratio and velocity gates. Margins were calibrated from the two development panels and variation among the preceding pilot panels. The model, forward physics, noise, regularization and optimizer were unchanged. Each panel's random root is split again by protocol and variant. The independent validation root 3924029517 was obtained by POSIX cksum of the task ID followed by `-r1-paired-validation` with no newline after setting the limits. The second independent panel uses that root plus 250149, the same spacing as the two development roots. Both panels change anatomy, regional motion, preparation, tilt, timing, calibration, receive gain, ghosts, validity and noise. No seed or regime identifier goes to the fit.

The reproducible entry point is ./reproduce.sh. The copy at runs/r1/frozen/tests preserves the Role A verifier for replays if the independent reviewer replaces the task tests. The SHA-256 manifest of the entire handoff task is in runs/r1/task.sha256. The independent audit at runs/r1/audit.log checks response derivatives, the composite row norm, both aggregations and public limits. Each private run in runs/r1 records source hashes, reward, all gate measurements, cgroup CPU and peak bytes. verify1.py checks replay equality, native checks, deterministic metrics, control failures, margins and time. The build tag is removed after verification. This is direct Docker verification for Role A. Independent Role B review and Harbor runs remain pending.
