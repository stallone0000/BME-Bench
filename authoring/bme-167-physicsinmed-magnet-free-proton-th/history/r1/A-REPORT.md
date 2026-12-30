# Role A hardening report · Round 1

**Ready for independent Role B review.** The task remains one CPU-only planning problem in T10_TDST. The archived task is unchanged. The test suite in the live package is the Round 1 adaptation of the prior independent verifier. Prior B and C verdicts belong to Round 0.

## What changed

The phantom is rescanned three times. The controller sees two respiratory classifications. A shared initial pass separates into two possible second passes, then four possible third passes for six paths. A schedule contains 140 reservations with four gates and five ranges each. Just 60 reservations execute per path. All 2,800 columns are evaluated at all 270 material sites for all six traces, including alternatives that are mutually exclusive. The scenario order is shuffled. A single common pulse decision at every shared node enforces the information restriction. This is offline policy planning with feedback during execution. The forecasts are available during planning.

Every pass leaves an irreversible dose field. Dose after the first and second passes is scored against the proportional prescription. The controller meters integrated fluence in eighths. A first-order range-shifter heat model carries previous losses through absolute pulse times and across both branch points. The peak is checked at each pulse, so cooling at the end cannot excuse a prior overrun. The objective combines target error, inter-scenario spread, distal tissue, interim dose and heat. Each axis has a pooled bound and a worst-case bound in every regime. Final DVH and tissue peaks apply separately to every path.

The six regimes use a steep wedge, a rib-like absorber with split latencies, a curved target next to heterogeneous tissue, abrupt respiratory drift, long dwell with registration offsets, and a combined field. Variants change orientation, depth, switching and exposure. All seven nodes share the same geometric scoring frame. Each node has a distinct registration and motion history. See PROVENANCE.md for the source mapping and benchmark assumptions. This is a synthetic engineering stress test. Cooling, quantization and acceptance numbers do not describe a validated device.

## Archived trajectory

The original trial is identified in a-controls/r0_winner/source.txt. Two shell writes at events 36 and 52 and the two later patch calls at events 81 and 108 are preserved verbatim. The first extraction with the commands alone passed the archive but differed on two case scores. The final control includes both patches. verify-replay.py compares all four inputs with the captured trace, checks all reported original per-case metrics against an archive replay and verifies that both installations produced identical hashes for the three engine files. See results/r1/replay-proof.txt.

The original optimizer relaxes fluences over alternatives, prunes them by repeated fits, then uses curved swap models with joint bounded refits. It assumes that all reservations fire together. Each live path in Round 1 receives only a subset of those pulses. Its timing and unit transport still pass. **All twelve cases fail target and interim dose criteria even if the pulse-grid violation is ignored.** The verifier retains the physical replay for this diagnosis. The original task scored 1.0 with 28/28, and the hardened task scores 0.0.

## Docker verification

All verification runs used linux/arm64 on DGX Spark with the image bmebench-a-bme-167-physicsinmed-magnet-free-proton-th:r1, two CPU cores, 4 GiB container memory, one BLAS thread, no network and no GPU. Every run used --rm. Each result has a machine-readable JSON and console log in results/r1. Development uses the shipped seeds. Fresh runs add 51482053 to each seed in a temporary copy of the generator. Development and fresh runs use identical acceptance limits and generation rules. The trial with offset 8519073 in first-oracle passed but showed inadequate reserves on a motion case and two peak doses. The next iteration at offset 19843721 in second-oracle also passed, but motion headroom in aggregate fell to 13.95%. The third iteration at offset 36109157 passed with several individual margins below 15%. This motivated extra active-set searches for tight plans. All three preliminary offsets are excluded from the final validation. The final optimizer was frozen before evaluating the new validation seeds. One worst-of-two target statistic had 24.20% reserve, so I tightened the common regime ceiling from 0.575 to 0.570 Gy. This calibration used the validation result. The solver, seeds, regime definitions, safety limits and all control algorithms remained fixed. The reference optimizer retains its original internal search scale. The before-tightening folder contains the previous limits, frozen file checksums and replay records. The final full runs use the stricter limit and match the same decisions. No failing plan was rescued by a threshold change.

| Run | Reward | Checks | Cases passed / 12 | Regimes failing | Seconds | Peak worker MiB |
| --- | --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 29/29 | 12 | 0 | 106.044 | 558.16 |
| dev2 | 1.0 | 29/29 | 12 | 0 | 102.223 | 558.17 |
| fresh1 | 1.0 | 29/29 | 12 | 0 | 115.602 | 558.17 |
| fresh2 | 1.0 | 29/29 | 12 | 0 | 107.058 | 558.16 |
| r0_winner | 0.0 | 13/29 | 0 | 6 | 184.2 | 284.05 |
| strong_competent_baseline | 0.0 | 19/29 | 4 | 5 | 110.447 | 558.14 |
| decoupled_or_static | 0.0 | 14/29 | 0 | 6 | 49.656 | 227.75 |
| standalone_bypass | 0.0 | 28/29 | 12 | 0 | 110.229 | 558.18 |
| nop | 0.0 | 3/29 | 0 | — | 5.841 | 177.81 |

* **strong_competent_baseline** models all branches and the full heat history, uses eight starts, coordinate pulse selection with NNLS refits, nonlinear bounded optimization and integer repair including gate and range changes. It chooses its best exact five-axis score across both direct rounding and repaired candidates. It passes all integration and column checks. It misses 8 cases across 5 regimes (R1, R2, R3, R4, R6) and both pooled motion and interim dose.
* **decoupled_or_static** solves the one-third prescription independently at each observation using the relevant scenario ensemble and integer weights. It cannot jointly compensate cumulative delivery errors.
* **standalone_bypass** substitutes an algebraically equivalent independent Gaussian for the required instance kernel. Its schedules and replayed statistics agree with the oracle. Only kernel intervention rejects it.
* **nop** leaves the starter untouched. It fails at the missing methods.

## Reference implementation

The oracle builds overlapping dose forms for live paths, including the two cumulative passes and scenario centering. It refits continuous weights with coupled range and gate exchanges. A separate propagation matrix models heat from all ancestors using the actual selected absolute end times. A high-power loss balances all five objectives. A triangular least-squares search retains candidate integer roundings before discrete single and paired exchanges update both dose and heat. The final selection evaluates rounded plans with peak and DVH safeguards. No regime names, phantom seeds, measured plans or hidden tables are consulted.

The fixed worker masks contributions in a matrix reduction. The verifier independently loops over each trajectory, reconstructs the selected end times from the raw gate and range indices and updates the heat recurrence and cumulative dose. Each case has a plan digest. Both repeated development runs match exactly on every digest and every metric. The two fresh runs independently match as well. All twelve fresh plan digests differ from their development counterparts. The slowest full run took 115.602 s out of 600 s (5.19×), the slowest planning worker 10.249 s out of 60 s (5.85×). Peak worker RSS was 558.17 MiB out of 3072.

## Measured results

Pooled statistics use Gy except for normalized heat. The failed controls are included for comparison.

| Run | target | motion | distal | interim | heat |
| --- | --- | --- | --- | --- | --- |
| dev1 | 0.45786 | 0.10409 | 4.79661 | 0.43710 | 2.75157 |
| fresh1 | 0.45375 | 0.10266 | 4.79332 | 0.43417 | 2.75557 |
| r0_winner | 6.12727 | 1.21965 | 1.92164 | 3.57750 | 2.01731 |
| strong_competent_baseline | 0.48180 | 0.13218 | 5.32791 | 0.52664 | 3.03742 |
| decoupled_or_static | 0.63422 | 0.38066 | 6.26952 | 0.43406 | 3.20768 |
| standalone_bypass | 0.45786 | 0.10409 | 4.79661 | 0.43710 | 2.75157 |

The following percentages use 100 × (1 − measured / ceiling). Each regime row uses the larger of its two unrounded case statistics separately for each axis. The binding pooled, regime and worst safety margins range from 15.754% to 23.535%. Individual case values, including the less demanding member of each pair, have 15.754% to 27.278% reserve against the regime ceilings. All displayed values are rounded after verification.

| Run | Group | target | motion | distal | interim | heat |
| --- | --- | --- | --- | --- | --- | --- |
| dev1 | pooled | 18.24 | 16.73 | 17.01 | 15.94 | 16.87 |
| dev1 | R1 | 17.68 | 22.59 | 16.88 | 17.48 | 16.52 |
| dev1 | R2 | 18.25 | 17.00 | 18.20 | 18.00 | 18.42 |
| dev1 | R3 | 21.60 | 22.14 | 19.42 | 20.97 | 20.02 |
| dev1 | R4 | 18.21 | 16.18 | 17.67 | 16.66 | 19.25 |
| dev1 | R5 | 18.30 | 20.95 | 19.09 | 23.02 | 15.75 |
| dev1 | R6 | 19.03 | 18.54 | 18.55 | 20.99 | 16.67 |
| fresh1 | pooled | 18.97 | 17.87 | 17.07 | 16.51 | 16.75 |
| fresh1 | R1 | 17.57 | 20.35 | 16.28 | 16.43 | 16.23 |
| fresh1 | R2 | 17.00 | 16.79 | 17.04 | 18.33 | 16.11 |
| fresh1 | R3 | 19.68 | 20.04 | 18.77 | 19.52 | 17.62 |
| fresh1 | R4 | 23.54 | 20.80 | 21.57 | 18.96 | 18.23 |
| fresh1 | R5 | 19.61 | 23.11 | 19.99 | 19.81 | 19.87 |
| fresh1 | R6 | 18.91 | 22.01 | 19.16 | 23.15 | 17.93 |

Scenario safety reserves use the worst value over the whole suite. Floors use 100 × (measured / floor − 1).

| Run | Target peak | Distal peak | Entrance peak | D95 | V95 |
| --- | --- | --- | --- | --- | --- |
| dev1 | 16.51 | 19.69 | 18.01 | 19.09 | 18.97 |
| fresh1 | 17.83 | 17.49 | 17.97 | 18.29 | 16.92 |

### Per-case replay

| Run | Case | target | motion | distal | interim | heat |
| --- | --- | --- | --- | --- | --- | --- |
| dev1 | R1_wedge_pos | 0.46540 | 0.09798 | 4.78040 | 0.43214 | 2.67483 |
| dev1 | R1_wedge_neg | 0.46925 | 0.10140 | 4.94546 | 0.45387 | 2.84665 |
| dev1 | R2_delay_bimodal_a | 0.44993 | 0.10546 | 4.86160 | 0.45098 | 2.66920 |
| dev1 | R2_delay_bimodal_b | 0.46600 | 0.10873 | 4.86695 | 0.45053 | 2.78181 |
| dev1 | R3_dome_oar_het_a | 0.44691 | 0.10200 | 4.66070 | 0.42250 | 2.72726 |
| dev1 | R3_saddle_oar_het_b | 0.44159 | 0.10141 | 4.79474 | 0.43464 | 2.71020 |
| dev1 | R4_cough_drift_a | 0.43925 | 0.10981 | 4.49434 | 0.45836 | 2.75366 |
| dev1 | R4_asymmetric_drift_b | 0.46619 | 0.10628 | 4.89849 | 0.43834 | 2.54278 |
| dev1 | R5_long_dwell_a | 0.46270 | 0.10190 | 4.81406 | 0.42225 | 2.87280 |
| dev1 | R5_long_dwell_b | 0.46571 | 0.10356 | 4.77273 | 0.42337 | 2.78532 |
| dev1 | R6_compound_scale_a | 0.46154 | 0.10386 | 4.82361 | 0.43456 | 2.81276 |
| dev1 | R6_compound_scale_b | 0.45988 | 0.10671 | 4.84617 | 0.42369 | 2.84162 |
| fresh1 | R1_wedge_pos | 0.45295 | 0.10434 | 4.98110 | 0.45966 | 2.85251 |
| fresh1 | R1_wedge_neg | 0.46986 | 0.10207 | 4.95443 | 0.42914 | 2.85643 |
| fresh1 | R2_delay_bimodal_a | 0.45551 | 0.10640 | 4.93589 | 0.44916 | 2.78627 |
| fresh1 | R2_delay_bimodal_b | 0.47311 | 0.10900 | 4.91566 | 0.44860 | 2.86056 |
| fresh1 | R3_dome_oar_het_a | 0.45354 | 0.09697 | 4.78326 | 0.42902 | 2.72698 |
| fresh1 | R3_saddle_oar_het_b | 0.45785 | 0.10475 | 4.83344 | 0.44262 | 2.80900 |
| fresh1 | R4_cough_drift_a | 0.43585 | 0.10124 | 4.48863 | 0.40134 | 2.47981 |
| fresh1 | R4_asymmetric_drift_b | 0.43388 | 0.10375 | 4.66632 | 0.44573 | 2.78835 |
| fresh1 | R5_long_dwell_a | 0.44577 | 0.10073 | 4.76065 | 0.44104 | 2.67908 |
| fresh1 | R5_long_dwell_b | 0.45824 | 0.09912 | 4.71981 | 0.42679 | 2.73235 |
| fresh1 | R6_compound_scale_a | 0.44624 | 0.10140 | 4.67095 | 0.41420 | 2.69679 |
| fresh1 | R6_compound_scale_b | 0.46219 | 0.10216 | 4.80973 | 0.42269 | 2.79870 |

## Reproduction and audits

Run from this private directory. build.sh builds the image. replay-archive.sh replays the archived positive control. validation.sh accepts any of the nine run names above. system-audit.sh re-extracts the five upstream files and checks a hand-computed branching history with sibling exclusion, a nonterminal maximum and changing gate and range. audit.sh repeats the boundary probes and checks sensitivity to deleted endpoint handling, omitted volume factor and ignored latency. Run report.py after the matrix to validate results and regenerate the handoff, hashes, status and report. Remove the temporary image after runs.

The original MIT notice remains in tests/LICENSE. The participant workspace contains the physics port and a one-reservation finite-output smoke test. The engine signatures and prefixes are unchanged. PUBLIC-HANDOFF.md records the current public hashes. results/r1/task.sha256 covers the entire task package.
