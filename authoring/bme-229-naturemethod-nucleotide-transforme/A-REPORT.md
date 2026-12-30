# Role A verification, Round 2

This is one offline numerical systems task on the ARM64 compbio-gpu base image. The operator, tokenizer and masked vocabulary head remain the source adaptations documented in PROVENANCE.md. Only the History data class changed in the three modules. All sequences, model parameters, annotations and hardware policies are synthetic. The test measures encoder fidelity and makes no biological performance claim.

## What changed

A previous plan could reprogram every log coefficient. A post-fill admission now consumes the bank's single address write port, stalls updates to all its retained coefficients on the next call and permanently pins the new position's six coefficients while it remains resident. Eviction is irreversible. An admission can affect both later transitions, including a remasked position whose KV row has just refreshed. Early spending leaves substantially fewer free variables to match later moments. The hardware state is derived by the verifier and sent back with the current request only.

First-block attention to each interval is now itself a committed per-view measurement. When a second-block key reuses an embedding, it reuses that embedding's original interval trace through eviction of other keys, address shifts and mask changes elsewhere. Rollout composes that trace and original coordinate membership with current second-block probabilities. The first direct and final rollout masses enter the 60 hard moment equations along with intact and masked embedding means. Both direct maps and rollout enter Occupancy. Together with State, Response, Readout, Cache and Drift this gives six fidelity axes. Each has a pooled limit and a limit on every regime mean.

The oracle ranks constrained exchanges from a stale-aware quadratic approximation. It usually makes one early exchange per transition, can spend more to restore mask coverage, and uses the remaining write capacity at close. It differentiates the two-block replay including fresh traces and retained rows, removes frozen directions from optimization and projects the moment residual on the available degrees of freedom. Failed supports can trigger deterministic retries. The numerical fit uses all vocabulary columns via their Gram matrix. It has no access to workload generation, future requests or hidden scores.

## Verification design

I read the previous B report before editing. Its independent verifier was the starting point. The worker now owns the new flags, trace and coefficient tables, checks exact equality by position, and recomputes the rollout and all errors. The child copies and checks the additional state. The three interleaved probes cover initial, intermediate and terminal calls. The private probe script compares the worker against an independently expanded rollout, including the dense attention product, across both seed suites. Source and workspace checks and process separation complement the contract's restrictions on file access and evaluator inspection. They are not a general sandbox.

The reconstructed winner in ../a-controls/r1_winner (relative to r2/) replays trajectory steps 10, 20, 32, 39, 43 and 48. Its entire file is installed unmodified in both containers. The archived verifier awarded 1.0 and compare.py reproduced every pooled, worst, per-regime and maximum moment value in the original trial exactly. See old/ and comparison.log.

## Calibration record

The initial second-block-only experiment and cal_0 used a longer fit. They took over 140 seconds under load. The fast trial shortened the optimizer schedule. I then applied the bank locks to both layers. The first full-lock pilot (dual, offset 0) missed conservation on two narrow-interval calls. An aggressive repair variant (reserve) made that pilot worse by spending more writes and missing three calls. The selected method limits early spending and uses interval availability on late retries. These exploratory results remain in r2/ and illustrate sensitivity to the sequence of commitments. No guarantee is made for arbitrary replacement streams.

The other full-lock calibration batches (dual_cal and third_cal) used offsets 809000 and 320600. I used 809000 for development. The validation generator changes only the offset and independently regenerates encoder weights, DNA, interval annotations and mask trajectories. The paired probe checks all 48 distinct model seeds and loci and 192 distinct mask batches. Both suites include the six workload families inherited from the previous independent verifier.

The original validation offset 1936241 exposed a terminal conservation failure in the fragmented regime on both repeats. In that scan a second write in the penultimate transition left 11 locked positions in the last call. I retained the ordinary policy and added a recovery search that explicitly favors exchanging frozen addresses after repeated failures. It uses up to 24 deterministic trials. The isolated four-call reproducer (targeted) reached 2.58e-9 at that terminal call. Its wrapper intentionally runs only one scan and therefore cannot satisfy the full 96-call gate. I preserved the original failed full runs under initial/. The final full rerun of this workload is regression/. I reserved another independent seed offset after this change for the actual validation pair. The five negative controls use the same frozen public files, markers, generator, verifier and thresholds as the final oracle. Changing the private solution does not affect those controls.

The final fresh validation offset is 3182747. The generator was frozen after the recovery change and before scoring. The probe checked 14,190 carried and 2,514 refreshed retained rows, with 4,032 changes in sorted slot offset. Oracle and control scores use unrounded values. The independent input resampling, repeatability and margins describe the tested workloads. Blind verification on a different stream remains Role B's responsibility.

## Final Docker matrix

Each run directory under r2/ holds results.json, reward.txt and run.log. Address and moment columns count passing calls out of 96. Time includes the driver. RSS is the sum of worker and compiler peaks.

| Run | Reward | Checks | Address | Moments | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| dev_a | 1.0 | 21/21 | 96 | 96 | 83.027 | 1507.8 |
| dev_b | 1.0 | 21/21 | 96 | 96 | 66.663 | 1501.0 |
| val_a | 1.0 | 21/21 | 96 | 96 | 85.929 | 1498.3 |
| val_b | 1.0 | 21/21 | 96 | 96 | 81.211 | 1500.5 |
| regression | 1.0 | 21/21 | 96 | 96 | 100.858 | 1498.6 |
| r1_winner | 0.0 | 19/21 | 41 | 0 | 258.812 | 1482.6 |
| strong_competent_baseline | 0.0 | 20/21 | 96 | 50 | 263.633 | 1487.1 |
| decoupled_or_static | 0.0 | 17/21 | 84 | 0 | 11.465 | 1395.9 |
| standalone_bypass | 0.0 | 5/21 | 0 | 0 | 5.870 | 1312.7 |
| nop | 0.0 | 5/21 | 0 | 0 | 4.497 | 1313.0 |

The following counts use actual per-call failures of conservation, write commitments or coverage. They exclude any failure attributed only to pooled scores.

| Control | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---:|---:|---:|---:|---:|---:|
| r1_winner | 16 | 16 | 16 | 16 | 16 | 16 |
| strong_competent_baseline | 7 | 8 | 8 | 8 | 7 | 8 |
| decoupled_or_static | 16 | 16 | 16 | 16 | 16 | 16 |

The archived winner still passes all twelve fidelity checks on this workload. It fails the new rollout conservation check at all 96 calls and violates write commitments on 55. The strong control passes every write commitment and all twelve fidelity checks. Its 46 conservation failures come entirely after the first two calls of each scan. It fails 22 of 24 penultimate calls and all 24 terminal calls, with 15 to 23 positions locked. This separates delayed feasibility from ordinary numerical quality.

The strong control uses the same history-aware replay, frozen variables, six losses, one-write port handling, constrained BFGS fit and rank-aware moment projection. It spreads nine admissions across the three transitions, attempts beneficial exchanges and retries up to six candidate supports per call. It lacks the oracle's reserve policy. The static control retains the initial bank support and independently re-estimates the two layers' offsets by a quadratic fit. The standalone control successfully exercises the optimizer as a separate library but leaves the required entry point untouched. The nop control leaves the entire starter untouched.

## Numerical margins

Headroom is 100 times (limit minus error) divided by limit, before rounding. Worst is the largest regime mean for that axis. R1 through R6 denote sliding, jump, skew, fragmented, oscillating and narrow-interval regimes in order.

| Scope | Axis | Limit | Dev | Margin | Validation | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | State | 0.158 | 0.1257965 | 20.38% | 0.1276110 | 19.23% |
| pooled | Response | 0.101 | 0.0795643 | 21.22% | 0.0804378 | 20.36% |
| pooled | Occupancy | 0.045 | 0.0355653 | 20.97% | 0.0354097 | 21.31% |
| pooled | Readout | 0.109 | 0.0842966 | 22.66% | 0.0890445 | 18.31% |
| pooled | Cache | 0.131 | 0.1038644 | 20.71% | 0.1060059 | 19.08% |
| pooled | Drift | 0.156 | 0.1207433 | 22.60% | 0.1221731 | 21.68% |
| worst | State | 0.174 | 0.1411891 | 18.86% | 0.1374015 | 21.03% |
| worst | Response | 0.11 | 0.0869366 | 20.97% | 0.0858437 | 21.96% |
| worst | Occupancy | 0.049 | 0.0386924 | 21.04% | 0.0375161 | 23.44% |
| worst | Readout | 0.121 | 0.0927585 | 23.34% | 0.1002428 | 17.15% |
| worst | Cache | 0.141 | 0.1116139 | 20.84% | 0.1185965 | 15.89% |
| worst | Drift | 0.174 | 0.1404111 | 19.30% | 0.1388535 | 20.20% |

The slowest full verification took 100.858 seconds, giving 5.55× against the inner 560-second cap and 5.95× against the outer 600-second cap. The largest oracle moment residual was 9.94e-09. The tolerance, RSS and process lifecycle checks are hard validity rules. Headroom calibration applies to all twelve continuous fidelity limits. Both pairs of repeated runs matched exactly on all per-call measurements, regime means, maxima and pooled scores.

dev_a used 130 writes and enforced 272 retained position locks, including 11 where only the permanent pin was active.

val_a used 133 writes and enforced 287 retained position locks, including 18 where only the permanent pin was active.

## Reproduction

Run build.sh in r2/ to build the named image. Run matrix.sh with dev_a dev_b val_a val_b r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop as its arguments. Each name invokes run.sh in a fresh offline container with two CPU equivalents, all four thread limits set to two, a four GiB cap, automatic removal and cleanup traps. Run ./run.sh regression /solution/solve.sh initial/validation for the repaired workload. Run probe.sh separately. Run r2/audit.py from the authoring directory using the Harbor environment, then manifest.sh and finish.py from r2/. Remove the Round 2 tag after use. The old B and C reports refer only to Round 1.
