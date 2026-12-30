# Role A report for Round 2

## What changed

The same two functions accept the same inputs. The service now has to preserve both surviving mass for every ancestral count and the entire response to a neutral population split, including all four log derivatives. In each of four experiments the odd and even intervals carry distinct shifts. Their cross derivative couples changes in size to changes in directed migration. Five pulses delete lost or fixed variation. Every interval also adds a mutation column which continues through the remaining pulses. The service evaluates its normalized spectrum at each horizon. The denominator and its first and mixed derivatives depend on the trajectory.

One calibrated cache is reused at all six horizons. This couples the two boundary conditions, the weighted calibration and five error budgets. The five axes separately limit inherited level, inherited first partials, inherited mixed partials, normalized mutation level and first partials, and normalized mutation mixed partials. Each has four worst-history ceilings plus a pooled mean over all twelve histories. The public smoke check still checks just a single constant 4×4 shape and type example. The task remains an offline population-genetics calculation. PROVENANCE.md records the exact upstream source correspondence and the benchmark extensions.

## Mechanical comparison

The archived trial was recovered from its two successful source writes and seven subsequent patches using r2/recover.py. The unchanged submission passed 27/27 on the Round 1 verifier before task edits. Its JSON matched the original trial after excluding elapsed time and peak RSS. The two results and trial digests are linked by r2/winner-proof.json. The same files in a-controls/r1_winner scored 0.0 on the frozen verifier. Across the 12 scored histories its worst scaled uncompressed error was 4.61e-12, and its largest mass error was 6.88e-15. The new split errors ranged from 0.00314 to 0.00725 against 2e−8. Even ignoring split errors, 12 of 12 histories exceeded a replay ceiling.

| Control | Passed of 28 | Reward | Histories over a replay limit | Regimes over a replay limit | Five pooled means |
|---|---|---|---|---|---|
| r1_winner | 9 | 0.0 | 12 | 4 | 0.33940 / 2.40030 / 17.38941 / 1.88066 / 6.75231 |
| strong_competent_baseline | 15 | 0.0 | 12 | 4 | 1.50916 / 12.19823 / 9.02956 / 1.71023 / 2.26096 |
| first_order | 15 | 0.0 | 12 | 4 | 0.58699 / 0.80300 / 14.53826 / 0.26493 / 4.14169 |
| decoupled_or_static | 15 | 0.0 | 12 | 4 | 1.40616 / 13.26994 / 11.11755 / 3.69689 / 4.27282 |
| standalone_bypass | 24 | 0.0 | 0 | 0 | 0.83804 / 1.14063 / 1.42518 / 0.37720 / 0.75628 |
| nop | 2 | 0.0 | unscored | unscored | starter raises |

The two-occurrence baseline fits a complete odd/even cycle, including the first pulse, normalized derivatives and mixed responses. It uses the oracle's analytic adjoint, preconditioner and full 960-iteration budget. Holding its cache fixed, it met all five local limits for every history through occurrence two. By occurrence three every history had failed at least one limit. See r2/horizon.log for peak-to-limit ratios through each horizon. The static control optimizes one interval. Both preserve all hard invariants. The first-order control fits all six horizons and both first partials, omitting the mixed terms in the objective. Every history passes the three non-interaction limits under this control and fails both interaction limits. The standalone implementation uses the full optimizer and reconstructs default operators internally. All its ordinary cases pass. The four scaled-factor calls detect the substitution. The nop image is untouched.

I added archive mode to the private launcher while three containers were active. The shell reported a parsing error after receiving their complete verifier logs. I repeated the three runs with the finished launcher and used the clean repeats for this report. The original logs are retained under r2/pre-repeat. The non-resource cases match exactly as checked in r2/confirm.py.

## Oracle and validation

The private solution enforces both boundary conditions in the two frames, differentiates the calibrated projections, and optimizes a sequence of smooth peak objectives through the complete recurrence. Only the four publicly scored grid and rank combinations require the iterative fit. For other sizes it returns a calibrated constrained SVD initialization. The grader independently integrates and composes epoch maps, calibrates by QR and checks one bivariate experiment at a time using the reciprocal of mutation mass. A separate complex contour calculation of the four coefficients against perturbed maps on each grid agreed on all five scores within 4.4e−11. See r2/crosscheck.log and r2/gradient.log. The domain and limit audit in r2/data-audit.log checks the 24 distinct scored histories against the public contract.

The development seed is 63620911. A second calibration draw used 48093221. After freezing task and control hashes, r2/freeze drew holdout seed 1921956768720876440. Only that seed changes in r2/validation.py. Epoch clocks, endpoint slopes and probes are resampled for all 12 histories. Both suites share the four designs, 12 underlying demographic templates and fixed edge cases. This validates new draws within those designs. No claim is made for unrelated demographic distributions. The earlier *cal* runs used provisional limits and are excluded from final results.

All runs below passed 28/28 with reward 1.0. Per-seed repeated runs agree on every non-resource case. The grader also compares all eight arrays after intervening calls.

| Run | Elapsed seconds | 580 s factor | RSS MiB | Max threads |
|---|---|---|---|---|
| dev1 | 58.603 | 9.90× | 262.62 | 2 |
| dev2 | 64.868 | 8.94× | 262.0 | 2 |
| validation1 | 64.705 | 8.96× | 261.84 | 2 |
| validation2 | 68.048 | 8.52× | 260.95 | 2 |

## All 25 quantitative limits

The score columns follow contract order. Per-grid rows take the maximum on each axis across that grid's three histories. Pooled rows use the unweighted twelve-history means. Headroom equals 100 × (1 − score / limit). Exactness tolerances and resource caps are separate hard checks.

| Regime | Limits | Dev | Fresh validation | Headroom across both |
|---|---|---|---|---|
| 6×6 | 0.90000 / 1.21000 / 1.51000 / 0.40000 / 0.80000 | 0.72151 / 0.96774 / 1.21846 / 0.32048 / 0.63953 | 0.73148 / 0.97590 / 1.21669 / 0.32321 / 0.64539 | 18.72%–20.06% |
| 7×5 | 1.12000 / 1.52000 / 1.90000 / 0.50500 / 1.01000 | 0.89775 / 1.22415 / 1.52425 / 0.40627 / 0.81053 | 0.90000 / 1.22741 / 1.53349 / 0.40880 / 0.81166 | 19.05%–19.84% |
| 4×8 | 1.34000 / 1.84000 / 2.30000 / 0.61000 / 1.22000 | 1.07339 / 1.47786 / 1.84932 / 0.49043 / 0.97972 | 1.07543 / 1.48438 / 1.85600 / 0.49226 / 0.98300 | 19.30%–19.90% |
| 6×7 | 1.20000 / 1.63000 / 2.04000 / 0.54000 / 1.09000 | 0.96015 / 1.30522 / 1.62512 / 0.42957 / 0.86371 | 0.97116 / 1.34216 / 1.66524 / 0.44448 / 0.88841 | 17.66%–20.76% |
| Pooled | 1.04000 / 1.42000 / 1.77000 / 0.47000 / 0.94000 | 0.83804 / 1.14063 / 1.42518 / 0.37720 / 0.75628 | 0.84104 / 1.14608 / 1.43014 / 0.37904 / 0.75988 | 19.13%–19.74% |

All binding margins span 17.66% to 20.76%. The slowest oracle had 8.52× compute headroom. Timings cover the verifier including reference generation, excluding Docker build and installation of the two solution files.

## Reproduction

Use the private run and batch helpers from this authoring directory. Run ./run build, then ./batch dev1 dev2 validation1 validation2 r1_winner strong_competent_baseline first_order decoupled_or_static standalone_bypass nop. To replay Round 1 use SUITE=archive ./run bash /private/r2/grade r1_winner after the build. The existing r2/validation.py holds the frozen validation seed. Do not rerun the seed generator for reproduction. Per-run JSON and reward logs are in r2/. The controls and task have separate SHA-256 manifests. The original Round 1 authoring snapshots are in r1/pre-r2 and the archived task remains in easy-pool. Prior B and C reports refer to Round 1.

The image tag was bmebench-a-bme-233-bioinformati-faster-inference-of-c:r2. Docker ran on ARM64 with two CPUs, 3 GiB, no network, automatic removal, a named cleanup trap and all four specified thread variables set to two. The private solution and verifier stay outside the workspace build. PUBLIC-HANDOFF.md lists the nine public digests. Ready for independent Role B review.
