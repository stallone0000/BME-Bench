# Role A repair and verification

## Boundary repair

The entrance path was indexed by a signed displacement offset. It could wrap at the left boundary and access column 41 even for an exact sample at the right boundary. The oracle and the Role A numerical controls now use the same bounded lookup. They evaluate the CT at the nearest endpoint outside the field and retain the displaced world x for the lateral profile. No changes were made to the reference transport, case generator, verification tolerances or safety checks.

The private edge regression in development/check_edges.py uses unequal end columns, two off-axis beams, fixed and moving sites, exact endpoints, fractional shifts and excursions beyond each end. The largest absolute error was 3.55 × 10⁻¹⁴ Gy. In disposable containers audit.sh checks that removing the upper bound throws an index error, removing the lower bound corrupts six values, dropping the volume correction corrupts 48 values and omitting range latency shifts starts by up to 500 ms. See results/repair/edges.log.

## System and optimizer

PROVENANCE.md maps the paper and source commit. In a disposable ARM64 container, running extract.py from the read-only checkout reproduced all four Python modules and beam.dat byte for byte. The depth integral and Gaussian width derive from the upstream 170 MeV simulation. The retained Point objects carry switch-dependent exposure times. The solver samples displacement at three times in each dwell, converts HU to stopping power, accumulates fixed and moving water depths and applies the volume correction through the upstream beam kernel. The worker sums the chosen columns and calls the ported radiation criterion. The verifier perturbs both calibrations and rescales optimizer inputs, replays each selected plan and compares every candidate column to its own binary64 implementation.

The 12 acceptance cases form six pairs. They vary the sign of the wedge, latency and respiratory phase, curved distal geometry and tissue heterogeneity, cough and drift, long dwell and couch offsets, and combinations of these factors. Each case has 63 reservations, five gates, seven ranges, 378 monitored voxels and five or six traces. One common schedule selects among 35 alternatives per slot.

The optimizer initializes multiple schedules by minimizing a quadratic approximation and refitting nonnegative fluences. It projects proposed column swaps against the remaining active set, verifies gains by exact refits and polishes the bounded weights with analytic gradients. A second exchange search uses the full dose objective. Tight plans can receive two more groups of five starts. The first changes the tradeoff between target and distal errors. The second places more weight on variation across traces. If the largest scaled error remains high, the last exchange search uses a higher power of the squared losses to emphasize large errors and uses more of the available peak-dose allowance. Candidate selection compares the worst scaled error. Internal optimization scales are distinct from the verifier limits.

## Calibration and reproducibility

The independent verifier had replaced the earlier development harness. The current validation.sh runs its 28 checks for every candidate. Dev uses the 12 original seeds. Fresh adds 2,000,003 to each acceptance seed in a temporary container copy. Holdout adds 3,000,017. This redraws motion timing, perturbations, ranges and gate assignments within the same physical families. Edge fixtures are unchanged.

Pooled motion tightened from 0.089 to 0.072 Gy because the corrected transport alone left 36.6% slack on the independent suite. After improving the solver, both dev and fresh passed all 28 checks under the original case ceilings. The original dev worst margins were 15.3% cold, 14.5% hot, 29.5% motion and 11.6% distal. To center the local margins, hot changed from 0.060 to 0.062 Gy, motion from 0.100 to 0.092 Gy and distal from 5.10 to 5.35 Gy. Cold and all absolute dose and coverage safeguards stayed fixed. The contract and verifier agree. The runs in results/repair/before-local-calibration and before-motion-refinement show identical per-case measurements for the same solver on each side of that calibration.

An extra holdout generated after calibration passed twice but exposed only 11.92% pooled motion headroom. This motivated the second group of starts and the higher-power refinement. Holdout became a stress regression after this refinement. The fourth suite (post1 and post2, labeled Unseen) adds 4,000,037 to every acceptance seed and was first generated after freezing the solver. All suites use the independent verifier and its case generator. The optimizer has a fixed RNG seed of 777 and receives no case seed or case identifier.

The frozen solver passed all four suites before final calibration. The holdout pooled motion margin was 14.96% and its worst motion margin was 24.35%. The unseen worst distal margin was 14.63%. The final mean motion ceiling is 0.073 Gy and the local motion and distal ceilings are 0.091 and 5.40 Gy. These calibration decisions used the observed margins. The fourth suite therefore tests solver generalization and also contributed to local threshold calibration. No case was removed. The before-final-calibration directory preserves the original measurements. All 28 checks ran again in each final run below.

Build with bash build.sh. For each run below use bash validation.sh followed by the run name. Use bash harbor-check.sh to run both native Harbor agents. Each direct Docker run uses a fresh network-disabled, two-CPU Docker container with a 3 GiB memory limit and no GPU. Times cover the full verifier, including worker launches and reference replay. Memory is the cgroup peak, including file cache. The per-case metrics and maximum errors agree across both runs of each suite. A separate verifier check repeats a full worker invocation and compares every output.

| Run | Reward | Checks passed | Seconds | Peak MiB | Timeout ratio |
| --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 28/28 | 66.893 | 869.0 | 8.97× |
| dev2 | 1.0 | 28/28 | 72.662 | 868.6 | 8.26× |
| fresh1 | 1.0 | 28/28 | 88.162 | 868.8 | 6.81× |
| fresh2 | 1.0 | 28/28 | 102.286 | 867.5 | 5.87× |
| holdout1 | 1.0 | 28/28 | 109.380 | 863.5 | 5.49× |
| holdout2 | 1.0 | 28/28 | 108.175 | 868.9 | 5.55× |
| post1 | 1.0 | 28/28 | 102.021 | 868.6 | 5.88× |
| post2 | 1.0 | 28/28 | 80.191 | 869.0 | 7.48× |

## Dose margins

The pooled value averages the twelve case RMS values. The worst value is the maximum case RMS. Headroom is 100 × (1 − value / ceiling). Floors reverse the sign. Dose units are Gy.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin | Holdout | Margin | Unseen | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean | cold | 0.084 | 0.064454 | 23.27% | 0.065775 | 21.70% | 0.067093 | 20.13% | 0.066002 | 21.43% |
| Mean | hot | 0.056 | 0.043911 | 21.59% | 0.045225 | 19.24% | 0.045452 | 18.84% | 0.044871 | 19.87% |
| Mean | motion | 0.073 | 0.055601 | 23.83% | 0.059579 | 18.38% | 0.061228 | 16.13% | 0.058204 | 20.27% |
| Mean | distal | 4.98 | 3.876005 | 22.17% | 3.865472 | 22.38% | 3.921223 | 21.26% | 3.930951 | 21.07% |
| Worst | cold | 0.09 | 0.072816 | 19.09% | 0.072841 | 19.07% | 0.073246 | 18.62% | 0.075634 | 15.96% |
| Worst | hot | 0.062 | 0.049248 | 20.57% | 0.051032 | 17.69% | 0.048523 | 21.74% | 0.049732 | 19.79% |
| Worst | motion | 0.091 | 0.070472 | 22.56% | 0.071718 | 21.19% | 0.069601 | 23.52% | 0.072050 | 20.82% |
| Worst | distal | 5.4 | 4.480148 | 17.03% | 4.381700 | 18.86% | 4.436662 | 17.84% | 4.567227 | 15.42% |

The absolute safeguards below apply separately to every scenario. They are reported at the most restrictive observed value.

| Safeguard | Limit | Dev | Margin | Fresh | Margin | Holdout | Margin | Unseen | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| max_target | ≤ 12 | 11.0887 | 7.59% | 11.0594 | 7.84% | 10.9786 | 8.51% | 11.0223 | 8.15% |
| max_entrance | ≤ 12 | 10.1521 | 15.40% | 9.9273 | 17.27% | 10.1524 | 15.40% | 10.1523 | 15.40% |
| max_distal | ≤ 9.2 | 7.8103 | 15.11% | 7.5777 | 17.63% | 7.8311 | 14.88% | 7.8347 | 14.84% |
| min_d95 | ≥ 7.8 | 9.2470 | 18.55% | 9.2670 | 18.81% | 9.2566 | 18.67% | 9.2426 | 18.49% |
| min_v95 | ≥ 70 | 72.8571 | 4.08% | 74.2857 | 6.12% | 77.1429 | 10.20% | 75.7143 | 8.16% |

Every oracle run has 756 legal slot choices across 12 cases, zero out-of-range fluences, zero integration failures and zero failed edge audits. Discrete constraints have no tolerance.

| Worker check | Tolerance | Dev max | Fresh max | Holdout max | Unseen max |
| --- | --- | --- | --- | --- | --- |
| coords | 1e-09 | 0 | 0 | 0 | 0 |
| beams | 2e-07 | 1.177e-13 | 1.195e-13 | 1.177e-13 | 1.203e-13 |
| dose | 2e-06 | 1.91e-13 | 1.976e-13 | 2.003e-13 | 1.923e-13 |
| report | 1e-08 | 0 | 0 | 0 | 0 |

## Control outcomes

The four Role A controls use the untouched starter, a separate working directory with its own planner, nominal-only optimization and a full multi-scenario numerical baseline. The last two use the corrected transport. The strongest control uses ten deterministic starts, up to 22 coordinate sweeps with exact slot minimization and global nonnegative least-squares refits, then bounded analytic-gradient L-BFGS-B optimization on all four criteria and peak penalties. The independent Role B implementations are marked b-. Both nop rows exercise the same untouched workspace.

| Control | Reward | Checks passed | Cases passed | cold | hot | motion | distal | Reason for failure | Seconds | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 3/28 | 0/12 | — | — | — | — | starter methods unchanged | 4.27 | 162.2 |
| standalone_bypass | 0.0 | 3/28 | 0/12 | — | — | — | — | starter methods unchanged | 3.70 | 163.0 |
| decoupled_or_static | 0.0 | 13/28 | 0/12 | 0.72945 | 0.66869 | 0.83869 | 4.16404 | cold, hot, motion | 40.74 | 748.1 |
| strong_competent_baseline | 0.0 | 13/28 | 0/12 | 0.12403 | 0.08553 | 0.10081 | 4.29215 | cold, hot, motion | 45.40 | 827.7 |
| b-nop | 0.0 | 3/28 | 0/12 | — | — | — | — | starter methods unchanged | 3.32 | 162.2 |
| b-standalone_bypass | 0.0 | 11/28 | 0/12 | 0.20685 | 0.08166 | 0.10862 | 5.25789 | kernel bypass and cold, hot, motion, distal | 39.25 | 748.3 |
| b-decoupled_static | 0.0 | 7/28 | 0/12 | 0.57319 | 0.66780 | 0.24882 | 7.38739 | transport errors and cold, hot, motion, distal | 22.83 | 748.5 |
| b-strong_relax_round | 0.0 | 12/28 | 0/12 | 0.71191 | 0.34347 | 0.17178 | 7.01457 | cold, hot, motion, distal | 33.32 | 748.5 |
| b-strong_kin_gate_range_joint | 0.0 | 12/28 | 0/12 | 0.63157 | 0.17289 | 0.10977 | 5.05317 | cold, hot, motion, distal | 34.71 | 748.2 |
| b-strong_mean_beam_joint | 0.0 | 12/28 | 0/12 | 0.55839 | 0.45275 | 0.91377 | 5.20394 | cold, hot, motion, distal | 32.59 | 748.4 |
| b-strong_10restart_cd_lbfgs | 0.0 | 13/28 | 0/12 | 0.12402 | 0.08553 | 0.10084 | 4.29239 | cold, hot, motion | 45.79 | 841.4 |

The Role A strong baseline passed all integrity, calibration, read-only, determinism and edge checks. Each row below lists the local RMS failures alone. Coverage and peak failures are recorded separately in the JSON logs.

| Case | cold | hot | motion | distal | Missed local axes |
| --- | --- | --- | --- | --- | --- |
| R1_wedge_pos | 0.136601 | 0.093452 | 0.103359 | 4.323895 | cold, hot, motion |
| R1_wedge_neg | 0.132178 | 0.088177 | 0.121855 | 4.745599 | cold, hot, motion |
| R2_delay_bimodal_a | 0.109194 | 0.075709 | 0.096725 | 4.151269 | cold, hot, motion |
| R2_delay_bimodal_b | 0.154180 | 0.107257 | 0.128060 | 4.544800 | cold, hot, motion |
| R3_dome_oar_het_a | 0.118862 | 0.080121 | 0.075200 | 4.981126 | cold, hot |
| R3_saddle_oar_het_b | 0.108195 | 0.075413 | 0.075324 | 4.033561 | cold, hot |
| R4_cough_drift_a | 0.141945 | 0.097957 | 0.128942 | 4.079625 | cold, hot, motion |
| R4_asymmetric_drift_b | 0.141237 | 0.101115 | 0.095442 | 4.305648 | cold, hot, motion |
| R5_long_dwell_a | 0.090263 | 0.064193 | 0.070370 | 3.648454 | cold, hot |
| R5_long_dwell_b | 0.110274 | 0.075034 | 0.107904 | 3.186858 | cold, hot, motion |
| R6_compound_scale_a | 0.128199 | 0.091081 | 0.097526 | 4.555960 | cold, hot, motion |
| R6_compound_scale_b | 0.117184 | 0.076795 | 0.109006 | 4.949015 | cold, hot, motion |

## Harbor 0.28.0

| Job in synth/a-repair-jobs | Reward | Passed | Verifier seconds | Worker RSS MiB |
| --- | --- | --- | --- | --- |
| bme-167-physicsinmed-magnet-free-proton-th-oracle-1798600681 | 1.0 | 28/28 | 82.955 | 345.12 |
| bme-167-physicsinmed-magnet-free-proton-th-nop-1798600681 | 0.0 | 3/28 | 3.877 | 176.71 |

The public digest and anonymity check is in PUBLIC-HANDOFF.md. The measured baselines establish discrimination for these implementations. No live frontier-agent trial was run. This benchmark evaluates simulated phantoms only.
