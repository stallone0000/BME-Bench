# Role A · Round 1 · Helix-pair shooting campaign

## Change in the inference problem

The archived solver treated jump counts and paired launches as measurements of a common reversible process. Its per-site roughness model, empirical smoothing and implicit differentiation were strong enough to pass all 71 original checks. The full literal extension bodies were recovered from the successful Harbor command recorded in the session referenced by HARBOR-SOL62M-R0.json. Running recover.py compares the saved sources to the trace without executing trace commands. The current driver and both public starter files match the archive byte for byte.

The new task keeps the inherited binary RCModel, TrainSet, selection coordinate and RCModelSelector in the submission path. The source map and limitations are in PROVENANCE.md. The upstream checkout is c117fa88ae1ae2221c75987ff1dc81e100c1a99e. The two-helix geometry and kinetic landscape families come from the earlier independent workload. This remains a reduced simulation. No atomistic production, clinical outcome or experimental reproduction is claimed.

Each of six hidden acquisition regimes crosses twelve landscape families with twelve independent realizations apiece. The 864 shuffled windows contain 328,320 scored sites and 2,764,800 retained pairs. Regimes vary the sign of residual force, spatial pattern of incomplete logging and preference for archiving split outcomes. Two emphasize phase or approach dependence in the archive. The background landscapes vary pressure, barriers, contact packing, angular mobility, exposure holes and selection bias. A surface sees only one window. There is no cross-window training.

A reversible short-run fit recovers a restrained potential and can confuse a missed directional jump with a change of equilibrium. Released launches constrain a different landscape, but preferential retention distorts both split yield and the apparent mean number of bound arrivals. The contract describes both observation laws while leaving the latent parameters, fields, priors and estimators unspecified. The target remains the released process. Equilibrium mass, commitment and edge increments probe different failure modes of the shared inference.

Each site has four setup snapshots plus one per retained pair. The 2.5-fold reuse bound limits the proposal in every scored window. Split regret compares expected yield with the best allocation for that exact stock. Coverage rewards preserving the released reactive ensemble. The verifier checks both the pooled and six separate regime limits without rounding. It independently checks restart feasibility, so exceeding stock cannot be traded for improvement on a soft axis.

## Reference and controls

The oracle fits a periodic smooth physical landscape with side-chain features and two anisotropic log mobility fields. It integrates over possible jump capture fractions with a discrete mixture and carries the count fit and its precision into the release calculation. The restraint terms drop out of the released conductances. The estimator differentiates the absorbing boundary solution and jointly updates landscape and archive coefficients using the covariance of bound counts and split indicators. It retains no observations between windows. The selector allocates stock with a capped tilt of the estimated reactive ensemble.

The strong control uses the same nonlinear release inference and constrained planner with a quasi-Poisson treatment of missed records. It absorbs mean thinning into mobility and inflates count variance. It passes all hard checks and four of five pooled axes, but the remaining equilibrium bias fails in six regimes. The decoupled control handles the archive using a smooth logit model independent of the robust local fit for occupancy. Both controls complete the entire batch. The standalone control installs the full solution into another runnable tree, passes its smoke test and leaves the required hooks untouched. Its scores match the starter exactly.

Two further controls keep the complete oracle surface. Projecting only the reactive ensemble onto available stock loses too many splits. Maximizing expected splits with a small stock-proportional reserve loses reactive coverage. Both fail their opposing axis in all six regimes. The public interface check contains only dummy observations. Neither oracle code nor control code enters the build context.

The private verifier extends the previous grader. It checks the fixed files and prefixes, stages only five Python files, checks base-method routing, input stability and interleaved repeats, and passes only observation arrays to the batch driver. The pilot and final tests use the same CPU-only ARM64 base. File staging is a functional integration check within one container, without a malicious-code security guarantee.

## Docker results

Each of the four oracle runs passed 42/42. Development used seed 176503981. Validation used seed 3482094559, drawn after the limits and solution were fixed. Only the master seed changed in a temporary copy of the tests. Validation tests new draws from the same families. All metric dictionaries matched exactly on repetition within seed. Headroom equals 100 × (1 − loss / limit). Over all 70 comparisons it ranged from 16.09% to 23.69%.

| Axis | Dev pooled (margin) | Dev six margins | Validation pooled (margin) | Validation six margins |
|---|---:|---:|---:|---:|
| commitment | 0.0136969 (19.43%) | 19.09–22.86% | 0.0136724 (19.57%) | 17.80–23.69% |
| neighbor_diff | 0.0044056 (19.31%) | 19.55–21.24% | 0.0044648 (18.23%) | 16.09–20.85% |
| equilibrium | 0.0683309 (19.52%) | 17.86–23.58% | 0.0673181 (20.71%) | 19.53–23.36% |
| split_regret | 0.2026809 (18.60%) | 19.88–20.65% | 0.2026392 (18.62%) | 19.56–20.67% |
| reactive_coverage | 0.2234053 (18.76%) | 19.98–21.06% | 0.2236561 (18.67%) | 19.48–20.77% |

Full verifier times in dev1, dev2, fresh1 and fresh2 order were 53.85, 53.27, 57.728, 46.967 s. Worst time gives 10.39× overall headroom. Peak child RSS was 373.6 MiB against 3072 MiB. Each corresponding .log ends with the cgroup memory peak in bytes. Independent audit output follows.

```text
72/72 landscape-assay checks passed including embedded jump chain, detailed balance, LP and seam
peak absolute sensitivity error 4.594872260454963e-10
```

| Control | Reward | Passed | Regimes failing metrics | Pooled failures or batch disposition |
|---|---:|---:|---:|---|
| r0_winner | 0.0 | 5/42 | unscored | 510 s driver timeout. See independent numerical certificate below. |
| strong_competent_baseline | 0.0 | 35/42 | 6 | equilibrium 0.090228 |
| decoupled_or_static | 0.0 | 21/42 | 6 | commitment 0.025755, neighbor_diff 0.011000, equilibrium 0.134094 |
| standalone_bypass | 0.0 | 13/42 | 6 | commitment 0.372348, neighbor_diff 0.119310, equilibrium 0.304164, split_regret 0.305903 |
| nop | 0.0 | 13/42 | 6 | commitment 0.372348, neighbor_diff 0.119310, equilibrium 0.304164, split_regret 0.305903 |
| coverage_only | 0.0 | 35/42 | 6 | split_regret 0.281313 |
| split_only | 0.0 | 35/42 | 6 | reactive_coverage 0.632499 |

## Numerical certificate for the archived winner

The private witness takes the first 12 shuffled windows from each family, preserving their order. It uses the exact recovered hooks, the submitted driver, full development dataset and the final metric functions. Because every contribution is nonnegative, summing over just these 72 windows and dividing by **864** before taking the square root gives rigorous lower bounds on full-batch RMS. Even granting perfect performance on the other 792 windows, three losses exceed their limits. This conclusion survives removal of the restart cap and all runtime checks. The restart constraint independently fails on every witness window.

```text
budget violations 72 of 72 peak excess 0.028177345112367816
commitment RMS lower bound 0.029078732914208708 full limit 0.017
neighbor_diff RMS lower bound 0.006807075878493749 full limit 0.00546
equilibrium RMS lower bound 0.08524263050100131 full limit 0.0849
split_regret RMS lower bound 0.0768986729297179 full limit 0.249
reactive_coverage RMS lower bound 0.0677499115912594 full limit 0.275
Full-batch reward forced to zero even with perfect remaining windows and no budget check.
```

## Reproduction

Run from the private authoring directory. The runner builds only the round image, uses disposable named containers with two CPUs and all four thread settings at two, no network, 4 GiB container memory, read-only mounts and cleanup traps. The smoke test runs before grading. The solution limits its own BLAS parallelism to one within that allocation.

```bash
python3 recover.py
./recheck.sh audit witness r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop coverage_only split_only dev1 dev2 fresh1 fresh2
python3 report.py
docker rmi -f bmebench-a-bme-245-pnas-stim1-transmembrane-helix-dim:r1 || true
```

The active grading evidence is in results-r1. Earlier calibration, including a stopped preliminary replay with obsolete scoring, is excluded. The original B and C reports describe Round 0. This is a Role A rehearsal, pending independent Round 1 review.
