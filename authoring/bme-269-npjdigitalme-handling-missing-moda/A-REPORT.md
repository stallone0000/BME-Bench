# Role A repair verification

The repaired oracle restores the paired measurements and calibrates the frozen survival service in a single CPU worker. All figures come from the two-core, network-disabled ARM64 image built from the authorized base. The grader runs outside the candidate worker in that same container. There is no GPU request.

## Original counterexample

The frozen Role B verifier in `a-controls/repair/original` still uses all of the original limits, center seeds, transformations, scoring and 37 checks. The previous oracle had failed 18 of the 25 limits. The frozen verifier emits a PyTorch warning when viewing read-only arrays. The released verifier passes writable copies for scoring and retains read-only candidate inputs. The repaired run passed 37/37 with reward 1.0 in 76.727 s. The earlier independent generator in `a-controls/validation` has a different number of biological factors, much more frequent focal changes and a different signal-to-noise ratio. It also passed 38/38 in 51.669 s.

| Original suite | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.042234 | 0.112906 | 0.085559 | 0.008428 | 0.018892 |
| Referral | 0.039931 | 0.106327 | 0.078155 | 0.006641 | 0.016311 |
| Normalization | 0.037648 | 0.099140 | 0.064562 | 0.007286 | 0.015477 |
| Contamination | 0.046492 | 0.125634 | 0.105491 | 0.010079 | 0.022883 |
| Attrition | 0.044865 | 0.120523 | 0.094028 | 0.009706 | 0.020897 |

## Mechanism and repair

* The benchmark begins after descriptor extraction. In the grader, the pinned learner gathers present branches, embeds scalar features with missing-value padding, masks keys and queries, restores absent rows as zero latents and fuses the three streams through the fixed interaction head. It scores both sides of the audit and reruns the learner for each withdrawal. The oracle retains the upstream torch loss class, inclusive risk sets and death normalization. The slope comes from the convex partial-likelihood derivative with a flat-score tie at 0.25. Cumulative hazards count each tied death with the full monthly denominator. The private source map is in PROVENANCE.md.
* Six candidate partitions from normalized additive and slope-interaction residuals compete on robust regression cost. Joint refits update routes throughout. Two shared technical directions are solved by iteratively weighted least squares. Batch regressions carry their scale and location changes into the offsets, mixing matrices and shared loadings.
* Robust factor analysis separates the dominant clean covariance and coordinate-specific variance. Panel residuals estimate channel noise after technical correction. The masked covariance propagates both sources of uncertainty into the posterior. Preliminary patient fits supply batch medians, historical and evaluation covariance matrices and smoothed batch version probabilities.
* Sparse hypotheses compare local coordinate shifts with central changes propagated through the fitted mixing columns. A variance-scaled screen precedes conditional precision updates. The model includes focal changes on missing coordinates as latent causes without filling those coordinates in the output. There is no upper amplitude cutoff. Screening, a finite active set and approximate posterior decisions remain statistical approximations.
* Each of four families now covers three acquisition settings across eight independent centers. Two centers retain the original process, three emphasize reading noise and shifting focal prevalence, and three emphasize less distinctive mixing with shared drift and burst faults. All five errors bind both within each family and across the pooled service. The verifier checks the backbone digest again after worker exit, counts scientific imports in its time budget and avoids repeating the historical forward pass.

## Final Docker checks

The 38 checks comprise six interface and integrity checks, two calibration and survival validity checks, two repeatability checks, 25 error ceilings and three shutdown, time and memory checks. Results below use unrounded errors for all comparisons. Each consecutive pair had identical error vectors. The grader additionally repeated the first center after processing all 32. The private log directory contains the exact differences and complete check records. Five extra tied-month checks exercise constant scores, both slope endpoints and an interior optimum. Brute-force hazards and loss agree within 1e-12 on those checks.

| Run | Reward | Checks | Wall s | Shutdown s | Summed peak MiB | 600 s / wall |
|---|---:|---:|---:|---:|---:|---:|
| released1 | 1.0 | 38/38 | 70.864 | 1.125 | 1311.87 | 8.47× |
| released2 | 1.0 | 38/38 | 46.902 | 0.718 | 1312.20 | 12.79× |
| release1-1 | 1.0 | 38/38 | 64.380 | 0.680 | 1308.62 | 9.32× |
| release1-2 | 1.0 | 38/38 | 47.372 | 0.769 | 1306.81 | 12.67× |
| release2-1 | 1.0 | 38/38 | 75.242 | 0.671 | 1310.19 | 7.97× |
| release2-2 | 1.0 | 38/38 | 45.951 | 0.515 | 1309.24 | 13.06× |
| release3-1 | 1.0 | 38/38 | 61.560 | 0.985 | 1305.95 | 9.75× |
| release3-2 | 1.0 | 38/38 | 47.619 | 0.615 | 1306.71 | 12.60× |
| Untouched starter | 0.0 | 7/9 | 4.774 | 0.000 | 1091.03 | 125.68× |
| Standalone QC ridge | 0.0 | 13/38 | 20.909 | 0.465 | 1139.24 | 28.70× |
| Static transfer | 0.0 | 13/38 | 38.872 | 0.467 | 1144.00 | 15.44× |
| Coupled sparse baseline | 0.0 | 13/38 | 68.503 | 0.775 | 1178.02 | 8.76× |
| Joint EM and Huber MAP | 0.0 | 16/38 | 88.534 | 0.415 | 1144.82 | 6.78× |

## Error ceilings, results and margins

Headroom is 100 × (1 − error / ceiling). Binding reports the smallest margin for each metric across the five rows.

| Ceiling | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.057790 | 0.164500 | 0.113650 | 0.011880 | 0.026340 |
| Referral | 0.054290 | 0.154500 | 0.095300 | 0.009560 | 0.022760 |
| Normalization | 0.051700 | 0.144000 | 0.086670 | 0.010350 | 0.022470 |
| Contamination | 0.064390 | 0.194000 | 0.147750 | 0.014950 | 0.032000 |
| Attrition | 0.060980 | 0.177000 | 0.130090 | 0.012810 | 0.027960 |

| Development errors | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.045805 | 0.136586 | 0.090701 | 0.009512 | 0.020841 |
| Referral | 0.043534 | 0.127383 | 0.077416 | 0.007839 | 0.018776 |
| Normalization | 0.041590 | 0.122026 | 0.071503 | 0.008540 | 0.018103 |
| Contamination | 0.050949 | 0.152248 | 0.116695 | 0.012250 | 0.025932 |
| Attrition | 0.047148 | 0.144688 | 0.097191 | 0.009418 | 0.020553 |

| Development headroom | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled | 20.74% | 16.97% | 20.19% | 19.93% | 20.88% |
| Referral | 19.81% | 17.55% | 18.77% | 18.01% | 17.50% |
| Normalization | 19.55% | 15.26% | 17.50% | 17.48% | 19.44% |
| Contamination | 20.87% | 21.52% | 21.02% | 18.06% | 18.96% |
| Attrition | 22.68% | 18.26% | 25.29% | 26.48% | 26.49% |
| Binding | 19.55% | 15.26% | 17.50% | 17.48% | 17.50% |

| Unseen, 96 centers errors | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.045866 | 0.136365 | 0.093335 | 0.009257 | 0.020295 |
| Referral | 0.042986 | 0.123988 | 0.073915 | 0.007543 | 0.017411 |
| Normalization | 0.040901 | 0.119940 | 0.066615 | 0.008409 | 0.018082 |
| Contamination | 0.051030 | 0.153386 | 0.125512 | 0.010841 | 0.023777 |
| Attrition | 0.048548 | 0.148147 | 0.107298 | 0.010235 | 0.021909 |

| Unseen, 96 centers headroom | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled | 20.63% | 17.10% | 17.88% | 22.08% | 22.95% |
| Referral | 20.82% | 19.75% | 22.44% | 21.09% | 23.50% |
| Normalization | 20.89% | 16.71% | 23.14% | 18.76% | 19.53% |
| Contamination | 20.75% | 20.94% | 15.05% | 27.48% | 25.70% |
| Attrition | 20.39% | 16.30% | 17.52% | 20.10% | 21.64% |
| Binding | 20.39% | 16.30% | 15.05% | 18.76% | 19.53% |

Across the 96 unseen centers, pooled margins span 17.10–22.95%. The five binding margins span 15.05–20.39%. The closest result is Contamination Focal at 15.05%. The other Contamination endpoints include two nonbinding margins above 24%. Development and unseen results all use the same published thresholds.

## Discrimination

The untouched starter fails at restoration. The standalone control is a multi-output ridge map on the panel. The static control estimates a fixed set of factors and robustly projects observations. The coupled sparse baseline jointly estimates two versions, technical variation and per-batch shifts with accelerated sparse coding. The additional EM control is the exact competent baseline from the blind review, with two shared factors, channel variances, robust MAP reconstruction and full Cox calibration. All numerical controls complete the interface checks. Failure counts below are out of five continuous limits per row.

| Control | Pooled | Referral | Normalization | Contamination | Attrition |
|---|---:|---:|---:|---:|---:|
| Standalone QC ridge | 5 | 5 | 5 | 5 | 5 |
| Static transfer | 5 | 5 | 5 | 5 | 5 |
| Coupled sparse baseline | 5 | 5 | 5 | 5 | 5 |
| Joint EM and Huber MAP | 4 | 5 | 5 | 4 | 4 |

| Joint EM and Huber MAP | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.075969 | 0.163036 | 2.110376 | 0.024521 | 0.056036 |
| Referral | 0.078032 | 0.156040 | 2.139937 | 0.023192 | 0.057412 |
| Normalization | 0.069040 | 0.151716 | 2.085915 | 0.023633 | 0.051799 |
| Contamination | 0.080673 | 0.173949 | 2.069488 | 0.027578 | 0.061453 |
| Attrition | 0.076128 | 0.170442 | 2.146162 | 0.023680 | 0.053480 |

| Coupled sparse baseline | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.083224 | 0.244434 | 0.233511 | 0.017375 | 0.037187 |
| Referral | 0.077817 | 0.216432 | 0.183047 | 0.013407 | 0.031757 |
| Normalization | 0.074369 | 0.201889 | 0.155283 | 0.015170 | 0.031492 |
| Contamination | 0.091553 | 0.275184 | 0.308437 | 0.022785 | 0.047462 |
| Attrition | 0.089158 | 0.284232 | 0.287276 | 0.018139 | 0.038038 |

## Holdout accounting

The three registered holdouts each contain 32 independent centers with their own patient cohorts, panels, operating parameters and outcomes. The solution, contract and grader were hashed before new bases were generated. Only center seed bases differ. Each holdout ran twice. All three contribute equally to the 96-center estimates above. Each 32-center trial separately had to earn 1.0. The development set, calibration panels and earlier pilot results are excluded from these estimates.

The initial repair already passed the original counterexample. Its original holdout passed twice, but the Attrition focal margin was only 5.21%. Those seeds then became diagnostic data. A large fixed reduction in the focal penalty improved retention at the cost of a 7.3% Attrition repair margin. The final model estimates fault odds only on the preferred pilot routes and partially pools the log odds of rare focal changes with fault odds. This accounts for the separately scored classes. Four focal limits were tightened again before the next evaluation. Equal weighting of the two log odds passed all checks but left only 14.93% on development Normalization repair. That version and its three diagnostic panels are archived separately. The final version uses two parts focal log odds to one part fault log odds for the rare class. With the solver frozen, three new panels cleared all checks, but the average Attrition survival and withdrawal margins were 12.06% and 11.07%. These diagnostic panels became calibration data. The released caps use the development vector and all six diagnostic vectors, with one vote per 32-center panel. For each cell, the mean plus 0.2 sample standard deviations was divided by 0.795, bounded to keep a development margin around 17.5–26.5%, rounded to five decimal places and limited to the original blind cap. The last constraint takes precedence. This tightened 19 of 25 original limits and left six unchanged. The full calculation is in calibrate.py. The solution did not change during this recalibration. Only then were the three release panels drawn. No release results entered calibration. The pilot logs are retained under fresh1, fresh2, testbal and testbaldev. The preliminary folder contains earlier development and control results. The logs with the release prefix identify the final evaluation. Original-verifier regression logs are finalfrozen and finallegacy.

| Individual holdout margins | Preserve | Repair | Focal | Survival | Withdrawal |
|---|---:|---:|---:|---:|---:|
| 1 · Pooled | 20.59% | 16.98% | 17.17% | 21.46% | 22.46% |
| 1 · Referral | 20.84% | 20.93% | 24.23% | 20.13% | 24.68% |
| 1 · Normalization | 20.01% | 16.67% | 19.28% | 16.61% | 17.69% |
| 1 · Contamination | 21.09% | 19.96% | 14.72% | 27.62% | 23.37% |
| 1 · Attrition | 20.59% | 15.90% | 16.67% | 20.08% | 22.96% |
| 2 · Pooled | 20.22% | 17.16% | 15.96% | 20.57% | 22.83% |
| 2 · Referral | 20.34% | 21.14% | 19.71% | 18.15% | 23.25% |
| 2 · Normalization | 21.28% | 15.33% | 23.17% | 19.57% | 19.51% |
| 2 · Contamination | 19.39% | 21.32% | 13.94% | 22.75% | 24.72% |
| 2 · Attrition | 20.37% | 16.01% | 14.05% | 21.58% | 22.51% |
| 3 · Pooled | 21.08% | 17.17% | 20.50% | 24.21% | 23.57% |
| 3 · Referral | 21.29% | 17.18% | 23.38% | 25.01% | 22.58% |
| 3 · Normalization | 21.38% | 18.12% | 26.97% | 20.09% | 21.39% |
| 3 · Contamination | 21.76% | 21.52% | 16.49% | 32.08% | 29.00% |
| 3 · Attrition | 20.20% | 17.00% | 21.84% | 18.65% | 19.45% |

The 15–24% target applies to binding axes evaluated across the registered unseen suite. It does not hold for every single panel. Focal in Contamination falls below 15% on panels 1 and 2. Focal in Attrition also falls below 15% on panel 2. Survival and Withdrawal in Contamination exceed 28% on panel 3. These individual checks all passed the published limits. The holdout margins are measured estimates. Rare findings and outcome draws cause individual 32-center panels to vary. These measurements cannot predict every new generator or guarantee that a future agent will fail.

## Reproduction and audit

From the task root build environment/ with the prescribed local development tag. Use the offline build command below. In the private a-controls directory, use ./run-repair oracle released1 and ./run-repair oracle released2 for the development suite and repair/release-block 1 through 3 for the three private pairs. Use ./run-repair with nop, standalone_bypass, decoupled_or_static, strong_competent_baseline and repair/em (supply em as the second argument) for the controls. The harness fixes CPU threads and memory and disables networking. Each run writes a complete console record and JSON under repair/logs. The public digest list is in PUBLIC-HANDOFF.md. The private repair/manifest.json records the task file hashes and pinned commit. The separate repair/release directory holds the frozen task hashes and the three seed-only variants. The solver writes only the workspace survival module.

~~~bash
docker build --network=none -t bmebench-a-bme-269-npjdigitalme-handling-missing-moda:dev environment/
~~~

## Registered bases and artifact identity

* Panel 1 uses Referral 1081663649067, Normalization 1928172002173, Contamination 1194269708159, Attrition 1712384711057.
* Panel 2 uses Referral 1076882719070, Normalization 1893065783041, Contamination 1629006342642, Attrition 1587191288402.
* Panel 3 uses Referral 1400005666686, Normalization 1178721327925, Contamination 1066315924330, Attrition 1684921805759.

All final oracle logs identify the same generated survival.py SHA-256, fb1ed6cfa874cba118230b34481e51762a049237ddd6fac396d92773ba441bc7. The backbone SHA-256 is 479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59. The full task tree passed the private identifier scan.
