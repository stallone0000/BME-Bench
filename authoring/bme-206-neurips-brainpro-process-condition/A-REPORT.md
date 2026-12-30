# Role A engineering report, Round 2

**Ready for independent Role B grading.** Four oracle runs passed. All five controls failed. The old winner and the new full-covariance control each failed in 12 of 12 regimes. These are measured engineering controls. No new blind solver trial has been run.

## Task and provenance

The ARM64 CPU task remains one live reconstruction problem in T01_BSP, neuro-signal. The local upstream checkout is pinned at 776d73efa7718c2bd6675581dbcbb7f04870596d. PROVENANCE.md maps the manuscript and source. The original institutional license is retained with its non-commercial restriction. The benchmark runs the actual channel and region mapping, cue-based bank pairing, MaskedWindow, regional reconstruction loss, and nonlinear spatial forward pass. There are no patient recordings. The switched recorder and its limits are synthetic engineering extensions.

The solver must distinguish immediate cable pickup from the subsequent electrode response while the reference changes and feedback persists through missing packets. Each 20-sample output commits before the next callback. The first two buffered samples use the new route. The motion state and DC loop couple across frames. Only current metadata are supplied. architecture.md describes the method and pilot history. Public smoke covers two artificial packets.

## Reproducibility

Round 1 B-REPORT.md was read before editing and retained in round1. The winner was recovered from the recorded file writes, restore and final patch of trial PscQb69. The extraction script lives with its two unchanged Python files in a-controls/r1_winner. winner_check.log records the original 1.0 reward, file hashes and the match against the last listing of 115 reconstruction lines and 23 spatial lines before the comment-only patch. The old signature and frozen prefix still work.

The release image was built as bmebench-a-bme-206-neurips-brainpro-process-condition:r2. Each isolated run used --rm, two cores, a 3 GiB container cap, all four requested thread limits at two, and disabled networking. verify.sh installs the candidate and runs tests/test.sh. The validation driver changes only MASTER_SEED in a temporary copy. Development used 72819154. Validation used 740222103896541, drawn after the final freeze. Both suites cover 12 regimes of 20 sessions each. Repeats agree exactly on the 72 individual regime scores and both aggregate vectors for each suite. The replay and causality checks passed.

The gate logs are in gates. frozen.sha256 covers every task file. controls.sha256 covers the private control sources. public.py checks the license, anonymity list, resource declarations and contract ceilings. audit.log records 12 successful independent algebra checks and public smoke. report.py checks all release conditions against the measured logs. No pilot run is counted.

| Oracle run | Reward | Checks | Grader s | Shell s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| Dev 1 | 1.0 | 40/40 | 40.559 | 42 | 542.7 |
| Dev 2 | 1.0 | 40/40 | 32.863 | 34 | 543.08 |
| Fresh 1 | 1.0 | 40/40 | 32.984 | 34 | 543.98 |
| Fresh 2 | 1.0 | 40/40 | 29.736 | 31 | 544.46 |

Conservative runtime margin is 13.49× using the 580 s guard divided by the slowest shell time plus one second for timer resolution. The outer verifier allocation is 600 s. Continuous margin is 100 × (1 − score / limit). The observed range was 15.737% to 22.142% across both suites and all 12 pooled or worst-regime limits. All decisions use unrounded scores.

| Axis | Lock | Limit | Dev RMS | Margin | Fresh RMS | Margin |
|---|---|---:|---:|---:|---:|---:|
| combined | Pool | 2.28 | 1.832300 | 19.64% | 1.851907 | 18.78% |
| combined | Worst | 2.62 | 2.080681 | 20.58% | 2.132688 | 18.60% |
| slow | Pool | 0.92 | 0.737552 | 19.83% | 0.746896 | 18.82% |
| slow | Worst | 1.052 | 0.819070 | 22.14% | 0.846854 | 19.50% |
| rebound | Pool | 1.58 | 1.265586 | 19.90% | 1.294247 | 18.09% |
| rebound | Worst | 1.72 | 1.377172 | 19.93% | 1.414709 | 17.75% |
| increment | Pool | 0.865 | 0.695668 | 19.58% | 0.699408 | 19.14% |
| increment | Worst | 0.925 | 0.737901 | 20.23% | 0.743961 | 19.57% |
| features | Pool | 0.158 | 0.127226 | 19.48% | 0.128569 | 18.63% |
| features | Worst | 0.169 | 0.135251 | 19.97% | 0.142404 | 15.74% |
| seam | Pool | 0.795 | 0.639471 | 19.56% | 0.646247 | 18.71% |
| seam | Worst | 0.852 | 0.679223 | 20.28% | 0.694573 | 18.48% |

## Adversarial controls

| Control | Reward | Sessions | Grader s | Failed regimes | Pooled RMS in contract order |
|---|---:|---:|---:|---:|---|
| r1_winner | 0.0 | 31 | 19.333 | 12/12 | Lower bounds 6.1697 / 2.3874 / 4.8636 / 1.1300 / 0.3050 / 0.9858 |
| strong_competent_baseline | 0.0 | 240 | 101.529 | 12/12 | 2.4220 / 0.8144 / 2.6515 / 0.7610 / 0.1669 / 0.6418 |
| decoupled_or_static | 0.0 | 86 | 14.556 | 12/12 | Lower bounds 4.1493 / 1.8086 / 2.4714 / 0.9631 / 0.2775 / 3.6958 |
| standalone_bypass | 0.0 | 0 | 0.028 | — | Calibration rejection |
| nop | 0.0 | 0 | 0.018 | — | Calibration rejection |

* The archived winner passed calibration, shape, read-only and replay checks. In every regime even assigning zero error to every remaining session could no longer save any of its six metrics. All early exits obeyed the published lower-bound rule.
* The strong control fits the current motion transient and models the correct marginal variance of subsequent recoil, treating the two disturbances as independent. It retains the joint servo and source covariance, robust tap tracking, reference switching, delay model and endpoint correction. Rebound failed in every regime, with multiple violations in 5. Its pooled slow, increment and seam scores passed.
* The packet-local MAP control keeps pilot tracking and solves the current switched system with both sources of mechanical pickup, a phase-correlated rhythm prior and diffuse offsets. It loses the cross-frame posterior.
* The standalone weighted pseudoinverse and smoothing decoder uses a fine-electrode-only wrapper. Its standalone test and public smoke succeeded. It failed all six basis tests because it bypasses the grouped map. The untouched starter failed those tests with NotImplementedError.

The reported causal checks apply at the packet boundary. This verifier runs submissions in-process and relies on the stated prohibition on introspection or runner changes. Independent Role B verification and blind solver testing remain separate steps.
