# Role A repair and revalidation

## Scope

Role B reproduced six empty-field crashes, excessive organ losses in the dense libraries and an excessive residual on the completed regimes. The original Harbor result was 559/590. This repair changes only `solution/planning.py` in the task. The nine public digests, inference implementation, solve script, license and Role B verifier remain unchanged. Private evidence is under `repair/`. It supersedes the original calibration logs and earlier development harness.

## Execution path and fixes

* The supplied binary graph evaluates independent incoming transmissions. Each side combines the two scans through its confusion matrices. Each paired draw goes through both unilateral priors, the bilateral prior and the actual bilateral posterior. A subset sum over each posterior gives all 256 joint omission risks. The verifier traces these calls and independently checks the arrays to 2e-9. The standalone control exercises the same interface with direct state products and fails the call checks.
* A diagnostically eligible empty prescription gets a float64 zero vector. K is floored only for scoring. All other cases retain up to three lowest mean risks for each of K and K+1 among the positive-inclusive, strictly credible masks. The planner skips infeasible candidates and searches remaining eligible masks if the shortlist has no feasible delivery.
* All beam columns enter each LP, including shared columns. One weight vector covers the selected targets under all three setups. Every solve enforces the weight box, target ceiling at all levels, cord ceiling and 36 organ envelopes capped at 0.95. Per-column low-dose subregions initialize the objective. The next LP uses the eight lowest worst-setup doses of each delivered structure. The iteration stops at a repeated active set or six solves. Each candidate is rescored with its actual spared volumes. This is a deterministic heuristic with no claim of global optimality.
* The final score uses the mean of the three normalized organ losses plus 14 times normalized bath and 5.46 times normalized residual. Bath and residual receive more weight because the inner solves already promote organ sparing. The normalizers are the public pooled limits. No case identifiers, inferred regime labels, previous cases, seeds or grader data enter the solution.

The paper provides the drainage, observation and joint risk model. The setup matrices and dose constraints are synthetic engineering extensions. See PROVENANCE.md for the mapping and limits of interpretation.

## Validation

The ARM64 CPU image was built from the unchanged environment with the authorized dev tag. Each manual run used a fresh network-disabled 3 GiB container with two CPUs and the four thread caps set to two. From this authoring directory use `./run.sh LABEL oracle [BASE]` or substitute a control name. The default runs the frozen tests directly. The two independent stress suites substitute only the RNG base in a temporary verifier copy and redirect its launcher to that copy. All 480 phantoms per suite regenerate, with the same regime definitions, reference, boundary tests, scoring and cutoffs. Each row pair has exactly equal 60 regime means and five pooled results. The first stress suite was also used to evaluate an alternative initialization after the solution was frozen. It did not change the submitted solution.

| Run | RNG base | Passed | Reward | Seconds | Peak RSS MiB | Cgroup peak MiB | CPU cores | 570 s ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 202612300 | 590/590 | 1.0 | 30.288 | 87.29 | 57.12 | 1.902 | 18.8× |
| dev2 | 202612300 | 590/590 | 1.0 | 34.216 | 86.77 | 57.56 | 1.787 | 16.7× |
| unseen1 | 8172631 | 590/590 | 1.0 | 31.086 | 86.86 | 56.84 | 1.876 | 18.3× |
| unseen2 | 8172631 | 590/590 | 1.0 | 34.474 | 86.74 | 57.53 | 1.771 | 16.5× |
| fresh1 | 31012027 | 590/590 | 1.0 | 98.569 | 87.12 | 57.11 | 0.913 | 5.8× |
| fresh2 | 31012027 | 590/590 | 1.0 | 199.431 | 87.04 | 56.87 | 0.520 | 2.9× |

Harbor 0.28.0 in Docker returned 1.0 for oracle (590/590, 108.131 s verifier) and 0.0 for nop (25/590). Both jobs completed with zero exceptions. Native oracle means match the dev repeats exactly.

On the frozen suite and the first independent seed the four manual verifier times were 30.3–34.5 s. The native Harbor oracle retained 5.27× against 570 s and 5.55× against 600 s. During the additional fresh2 repeat the host one-minute load exceeded 60 on 20 logical CPUs. This repeat consumed 103.663 CPU seconds. Its 199.431 s wall time exceeded the 120 s engineering target and reduced the 600 s ratio to 3.01×. The shared host cannot guarantee a fourfold margin under that load. No time limit was extended.

## Headroom

Margins use 100 × (1 − value / limit) before rounding. Worst is the maximum of the twelve regime means for each axis. The five pooled ceilings are the binding trade-offs. The separate regime guards are unchanged and can have larger margins.

| Gate | Loss | Limit | Dev | Margin | Unseen | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled | Ipsilateral salivary | 0.159 | 0.1262913 | 20.57% | 0.1278655 | 19.58% | 0.1302001 | 18.11% |
| Pooled | Contralateral salivary | 0.162 | 0.1288717 | 20.45% | 0.1309181 | 19.19% | 0.1326511 | 18.12% |
| Pooled | Swallowing | 0.151 | 0.1200374 | 20.51% | 0.1217641 | 19.36% | 0.1234767 | 18.23% |
| Pooled | Bath | 1.378 | 1.1285168 | 18.10% | 1.1420715 | 17.12% | 1.1470482 | 16.76% |
| Pooled | Residual | 0.580 | 0.4728487 | 18.47% | 0.4515042 | 22.15% | 0.4662494 | 19.61% |
| Worst | Ipsilateral salivary | 0.194 | 0.1324170 | 31.74% | 0.1401074 | 27.78% | 0.1418351 | 26.89% |
| Worst | Contralateral salivary | 0.187 | 0.1348888 | 27.87% | 0.1441646 | 22.91% | 0.1454710 | 22.21% |
| Worst | Swallowing | 0.178 | 0.1261352 | 29.14% | 0.1342568 | 24.57% | 0.1363218 | 23.41% |
| Worst | Bath | 1.440 | 1.1663687 | 19.00% | 1.2146050 | 15.65% | 1.1775050 | 18.23% |
| Worst | Residual | 0.741 | 0.5447280 | 26.49% | 0.5393709 | 27.21% | 0.5445470 | 26.51% |

All five pooled axes fall in the requested 15–24% band on each suite. The three organ endpoints and residual also reach the more demanding 18–24% repair target on both new seeds. Bath reaches 17.12% and 16.76% on those seeds, below the 18% target. A second initialization giving higher priority to bath increased organ loss for little bath benefit. No grading thresholds changed. Some nonbinding worst-regime margins exceed 28%, as shown above.

## Mandatory checks per run

| Gate | Passed | Coverage |
|---|---:|---|
| Integrity and direct evidence | 30/30 | Pinned graph, modalities, model prefixes, bytecode and unit checks |
| Boundaries and invariance | 12/12 | Includes B08 empty mask, D and B extremes, exact percentile index, repeatability |
| Regime phantoms | 480/480 | Both distributions, positive inclusion, strict quantile, weight limits, all target, organ and cord checks at 1,440 setups |
| Regime means | 60/60 | Five upper bounds in each of twelve regimes |
| Pooled and resources | 8/8 | Five pooled losses, time, memory and CPU |

The six extra private analytic checks in `repair/regression.py` cover zero dose, shared columns without an owning target, shifted hot spots with cord exposure, infeasible first choices, exhaustion of the shortlist and useful expansion. There are no percentage margins on categorical checks or exactly active constraints.

## Controls

All four use the same frozen verifier and starter image. A dash means no complete score was available. Regime failures below count measured mean violations only.

| Control | Passed | Reward | Ipsi | Contra | Swallowing | Bath | Residual | Regimes failing ≥2 axes | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 25/590 | 0.0 | — | — | — | — | — | — | 2.893 |
| standalone_bypass | 33/590 | 0.0 | — | — | — | — | — | — | 3.700 |
| decoupled_or_static | 550/590 | 0.0 | 0.3060022 | 0.3099374 | 0.2953713 | 1.1283197 | 0.6163459 | 12 | 17.077 |
| strong_competent_baseline | 551/590 | 0.0 | 0.3673869 | 0.3730327 | 0.3532799 | 1.0552009 | 0.4864000 | 12 | 38.114 |

The untouched starter leaves assessment unimplemented. The bypass computes its own posterior and omits required calls. The static control chooses the lowest-risk minimum-size mask and minimizes full-volume envelopes. The strong control uses exact inference, the same risk shortlist and scalarization, robust full-volume initialization and iterative active-volume refinement with best-iterate retention. It passes the individual phantoms but exceeds all three organ limits in every regime.

## Per-regime comparison on the frozen suite

| Regime | Method | Ipsi | Contra | Swallowing | Bath | Residual |
|---|---|---:|---:|---:|---:|---:|
| regime_01_lateralized_standard | Oracle | 0.1197720 | 0.1221400 | 0.1138328 | 1.0931505 | 0.3496208 |
| regime_01_lateralized_standard | Strong | 0.3993942 | 0.4032357 | 0.3892456 | 1.0237472 | 0.3616600 |
| regime_02_midline_bilateral_coupled | Oracle | 0.1261217 | 0.1283178 | 0.1200083 | 1.1339353 | 0.5299326 |
| regime_02_midline_bilateral_coupled | Strong | 0.3870398 | 0.3916134 | 0.3758692 | 1.0425711 | 0.5560401 |
| regime_03_missing_modality_sparse | Oracle | 0.1324170 | 0.1348888 | 0.1261352 | 1.1532114 | 0.4971480 |
| regime_03_missing_modality_sparse | Strong | 0.3681710 | 0.3753822 | 0.3514117 | 1.0698510 | 0.5145740 |
| regime_04_discordant_false_positive | Oracle | 0.1292654 | 0.1312211 | 0.1228638 | 1.0942306 | 0.3524579 |
| regime_04_discordant_false_positive | Strong | 0.3582379 | 0.3633314 | 0.3455741 | 1.0201014 | 0.3689468 |
| regime_05_heavy_tail_posterior | Oracle | 0.1243230 | 0.1263918 | 0.1176879 | 1.1172947 | 0.5084213 |
| regime_05_heavy_tail_posterior | Strong | 0.3529416 | 0.3593302 | 0.3361015 | 1.0339442 | 0.5288522 |
| regime_06_tight_cord_constraint | Oracle | 0.1266153 | 0.1296298 | 0.1204276 | 1.1638278 | 0.4407348 |
| regime_06_tight_cord_constraint | Strong | 0.3806268 | 0.3854131 | 0.3670086 | 1.0870162 | 0.4489807 |
| regime_07_high_setup_sensitivity | Oracle | 0.1288078 | 0.1321260 | 0.1227707 | 1.1663687 | 0.5337067 |
| regime_07_high_setup_sensitivity | Strong | 0.3793665 | 0.3863090 | 0.3634841 | 1.0896847 | 0.5452356 |
| regime_08_strong_cross_dose_sharing | Oracle | 0.1258740 | 0.1277603 | 0.1197797 | 1.1230672 | 0.4282073 |
| regime_08_strong_cross_dose_sharing | Strong | 0.3663470 | 0.3712274 | 0.3547279 | 1.0593524 | 0.4400102 |
| regime_09_bimodal_parotid_trap | Oracle | 0.1204152 | 0.1230870 | 0.1147536 | 1.0890372 | 0.4931827 |
| regime_09_bimodal_parotid_trap | Strong | 0.3687173 | 0.3728382 | 0.3570272 | 1.0215175 | 0.5018468 |
| regime_10_swallowing_constrictor | Oracle | 0.1312887 | 0.1342686 | 0.1246985 | 1.1611183 | 0.5129701 |
| regime_10_swallowing_constrictor | Strong | 0.3683906 | 0.3752495 | 0.3527947 | 1.0774691 | 0.5336894 |
| regime_11_high_scatter_dense_bath | Oracle | 0.1255859 | 0.1282781 | 0.1189845 | 1.1358954 | 0.5447280 |
| regime_11_high_scatter_dense_bath | Strong | 0.3493601 | 0.3557076 | 0.3330460 | 1.0776289 | 0.5447280 |
| regime_12_multistress_large_library | Oracle | 0.1250093 | 0.1283506 | 0.1185066 | 1.1110643 | 0.4830746 |
| regime_12_multistress_large_library | Strong | 0.3300498 | 0.3367547 | 0.3130677 | 1.0595274 | 0.4922361 |

## Contract and anonymity

The contract fixes the side and bit order, paired draw weighting, scan missingness, index interpolation, strict risk comparison, all setup and sample indices, dimensionless doses, inclusive safety tolerances, tie treatment and aggregation order. A single pretreatment assessment has no time alignment or padding. The public smoke checks shapes only. The public audit verified source anonymity, executable mode, resource declarations and absence of host and mirror identifiers. The license matches the upstream LICENSE byte for byte outside the workspace.
