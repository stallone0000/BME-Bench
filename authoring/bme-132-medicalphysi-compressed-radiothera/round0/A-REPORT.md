# Round 0 engineering report

## Fit and execution

The supplied source snapshot has a real seeded dose compression kernel and a lifted constrained fluence optimization model. The source mapping and license identifier are in PROVENANCE.md. The task keeps the upstream split and the model branches for target overdose, underdose, organ penalties, neighboring beamlets, dose maxima, volume means and the auxiliary equality. The local case adapter replaces patient access and the commercial stack. The CPU base supplies NumPy, SciPy, scikit-learn, CVXPY and Clarabel. No downloads or accelerator are required.

The model starts from a dense voxel by beamlet array. Twelve three-dimensional settings alternate seven-field thoracic and nine-field pelvic analogues with 1600 disjoint stratified samples and 245 or 315 beamlets. Site-specific fractionation, sheared target ellipsoids, competing organ offsets, nonuniform gantry spacing, fan divergence, heterogeneous attenuation, field-dependent shifts, varying penumbra and two diffuse scatter scales change which columns matter. The exact regime tuples are in tests/anatomy.py. These are research phantoms and synthetic acceptance limits. No dose engine validation, patient care, leaf sequencing or clinical equivalence is implied.

The parent loads only the hashed framework prefixes. It calls the adapted split on each A and retains its exact CSR support. Initial factors set the residual seen by calibration. Slots and the two rank-eight arrays are the entire transmission budget. Two separate worker processes with different unprivileged IDs import the submitted extensions. The parent, container and agent remain root. The second process receives metadata and replacement arrays alone. The verifier uses fixed sizes, checks numeric types and rejects nonfinite values. It scores the submitted plan by assigning the lifted variables in the original modeling branches twice, on the submitted operator and on dense truth. The shape-only smoke deliberately accepts an empty starter. An unrelated standalone optimizer is never called. This boundary enforces the intended numerical interfaces, without claiming to sandbox hostile root code.

## Coupling and oracle

The field modes measure response to independent field loading, aperture concentration and signed tilts. The transpose tests measure organ mean and first-moment sensitivities. Sparse coefficients can change but their locations cannot. A plan alone cannot certify the operator, and accurate transfer on average cannot rescue a bad target tail, organ limit or treatment plan. The six pooled caps and twelve sets of individual caps apply simultaneously. The public contract fixes axes, grid edges, field order, fraction scaling, volume weights, ties, normalization and numerical tolerances.

The reference initializes by fitting the unknown background over the fixed support, solves a constrained fluence problem, then jointly optimizes sparse amplitudes and both factor blocks against kernel, forward, adjoint and plan errors. Low-dimensional spectral block preconditioning balances their gradients. It updates the plan anchor between two limited-memory quasi-Newton solves. The resulting fluence is checked for plan discrepancy and an additional joint refinement is performed when necessary. The delivery stage solves independently using the final calibrated representation and a small dose reserve. The strong control also has the complete measurement banks, masked weighted decomposition, plan feedback, bounded primary-coefficient optimization and the same constrained planner. It fixes its factors during the final sparse refits. This separates the effect of joint optimization from the ability to generate safe fluence.

## Reproduction

Run `./run.sh` in this directory from an ARM64 Docker host with the authorized base. The image tag is `bmebench-a-bme-132-medicalphysi-compressed-radiothera:dev`. The scored runs use automatic container removal, disabled networking, two CPUs and a 3 GiB memory limit with no extra swap in run.sh. The final image ID and complete measurements are in evidence/. Independent verification changes only the generator seed, from 83321 to 37641029. It resamples voxel clouds, volumes, anatomy and field angles within the same 12 stress families. Both suites were run twice after freezing the reference. There is no empirical claim about a blind frontier agent run.

Run `./extra-checks.sh` after building and `python3 report.py` after the run scripts finish. Remove the temporary dev image after the checks. The separate upstream audit mounted the original compression function read-only and compared its outputs with the adapted split on one phantom of each site. CSR values, indices, pointers and both factors were bit-identical. The extra standalone optimizer also independently produced finite nonzero fluence on both. See evidence/upstream.txt and audit_upstream.py.

The separate `audit_contract.py` recomputes all six metrics and all five safety quantities with direct dense multiplication, explicit per-panel and per-region loops, volume means and grid differences for 12 random fluences. Its absolute comparison tolerance was 1e-12. See evidence/audit.txt.

| Oracle run | Reward | Peak MiB | Elapsed seconds |
|---|---:|---:|---:|
| dev1 | 1.0 | 392.34 | 67.742 |
| dev2 | 1.0 | 390.47 | 82.201 |
| independent1 | 1.0 | 390.18 | 72.786 |
| independent2 | 1.0 | 387.51 | 83.559 |

Elapsed times include container startup, both smoke runs, solution installation and verification. The 600 second external timeout allows approximately 7.18× the slowest measured total. Both pairs yielded identical per-case and aggregate numerical records.

## Continuous gates

Headroom is 100 × (limit − measured) / limit. Worst means the highest measurement among all twelve cases, independently for each axis.

| Axis | Gate | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| Kernel | pooled | 0.0367 | 0.0297595394 | 18.91% | 0.029705818 | 19.06% |
| Fields | pooled | 0.0108 | 0.00877845034 | 18.72% | 0.00876006876 | 18.89% |
| Sensitivity | pooled | 0.00351 | 0.00286756455 | 18.30% | 0.00281423316 | 19.82% |
| Plan discrepancy | pooled | 0.000543 | 0.0004436517 | 18.30% | 0.000430906445 | 20.64% |
| Target | pooled | 0.0466 | 0.0377421775 | 19.01% | 0.0373305479 | 19.89% |
| Burden | pooled | 0.402 | 0.326307051 | 18.83% | 0.323853798 | 19.44% |
| Kernel | worst | 0.0385 | 0.031243421 | 18.85% | 0.0311193467 | 19.17% |
| Fields | worst | 0.0122 | 0.00975058116 | 20.08% | 0.00975532668 | 20.04% |
| Sensitivity | worst | 0.00405 | 0.00334055525 | 17.52% | 0.00312504272 | 22.84% |
| Plan discrepancy | worst | 0.000622 | 0.000497696627 | 19.98% | 0.000512221471 | 17.65% |
| Target | worst | 0.065 | 0.0504068352 | 22.45% | 0.0539044996 | 17.07% |
| Burden | worst | 0.438 | 0.356719281 | 18.56% | 0.351327433 | 19.79% |

## Hard gates

Coefficient shapes, rank, storage support, data sign, finite values, nonempty plan and intensity box were checked on every case. Reported storage is the count of real coefficients divided by dense size, excluding sparse indices. Safety excess is normalized by the prescription. Minimum target and coverage use the full matrix.

| Suite | Cases safe | Max excess on B / A | Minimum target | Lowest V90 | Minimum predicted dose | Coefficient share |
|---|---:|---|---:|---:|---:|---|
| Development | 12/12 | 0.0 / 0.0 | 0.820002 | 0.966667 | 0.033840 | 9.26%–11.57% |
| Independent | 12/12 | 0.0 / 0.0 | 0.827240 | 0.966667 | 0.032628 | 9.35%–11.66% |

## Mechanical controls

The private a-controls directories contain installation scripts. The untouched engine and an independent dense convex program installed outside the engine leave the empty starter plan in effect. Static uses the initial factors with the same constrained planner. Weighted completion uses two-sided spectral weighting, twelve support updates per fit and plan feedback. The strong variant adds two bounded primary refits and re-solves the plan. No baseline gets a different threshold or scoring procedure.

| Control | Reward | Safe cases | Pooled misses | Cases missing 2+ individual ceilings | Seconds |
|---|---:|---:|---|---:|---:|
| nop | 0.0 | invalid | empty plan | unscored | 7.379 |
| standalone_bypass | 0.0 | invalid | empty plan | unscored | 8.916 |
| decoupled_or_static | 0.0 | 11/12 | Fields, Sensitivity, Plan discrepancy | 12 | 14.306 |
| weighted_completion | 0.0 | 12/12 | Fields, Sensitivity, Plan discrepancy | 12 | 45.512 |
| strong_competent_baseline | 0.0 | 12/12 | Fields, Sensitivity, Plan discrepancy | 12 | 79.053 |

| Control means | Kernel | Fields | Sensitivity | Plan discrepancy | Target | Burden |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.0300521812 | 0.0160862851 | 0.0120173348 | 0.0100043716 | 0.0385679911 | 0.323345423 |
| weighted_completion | 0.0223986482 | 0.0164342827 | 0.0111460804 | 0.00162598855 | 0.0378694054 | 0.325312745 |
| strong_competent_baseline | 0.0275137022 | 0.0128748392 | 0.00785759334 | 0.0012895161 | 0.037813457 | 0.325640797 |

| Strong control regime (zero based) | Safety | Missed individual ceilings |
|---:|---|---|
| 0 | pass | fields, sensitivity, plan |
| 1 | pass | sensitivity, plan |
| 2 | pass | sensitivity, plan |
| 3 | pass | fields, sensitivity, plan |
| 4 | pass | sensitivity, plan |
| 5 | pass | fields, sensitivity, plan |
| 6 | pass | fields, sensitivity, plan |
| 7 | pass | sensitivity, plan |
| 8 | pass | fields, sensitivity, plan |
| 9 | pass | sensitivity, plan |
| 10 | pass | sensitivity, plan |
| 11 | pass | fields, sensitivity, plan |

## Calibration trail

The first two development variants passed both repetitions but a maximum-relative split made the tail sensitive to one discretized peak. At seed 51297043 the worst kernel had 13.94% margin on its original cap, and raising this one cap alone left several individual gates with less than 15% margin at seed 64123797. Logs of these pilots are in calibration/ and calibration2/. The final generator expresses a fixed physical cutoff of 0.033 Gy per unit through the original percentage API, so dense voxel sampling of a single peak no longer alters the cutoff. All cases retain the original tissue and field distributions. The reference gained a final recalculation and conditional refinement. The four pooled operator limits were recalibrated for the changed cutoff. All four of their worst-case caps were tightened. The revised development results are in calibration2/physical-*.log. The final ceilings were fixed before running the untouched seed.
