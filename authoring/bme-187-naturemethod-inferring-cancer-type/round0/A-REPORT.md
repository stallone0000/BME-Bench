# Round 0 engineering report

## Scope and integration

The fixed-topology input mode is the one used in the paper's simulated comparisons. The biological observations are synthetic cellular fractions of individual clones. No sequencing reads, clinical data, external models or downloads are needed. Clonal descent constrains mutation distance, witness placement, and when a repeated anatomical route represents an additional event. A change in one patient's set of explanations can shift the weight vector used to rescore every other member of its cohort.

The worker imports the workspace pipeline. It uses the vendored U-to-witness extension and tensors for every patient. The supplied code above both completion points and the driver are checked bytewise. Each panel goes back through the source migration, comigration, source-site, genetic-distance and organotropism scores and the submitted temporal function. The verifier recomputes all five quantities outside the worker, including 96 extra temporal checks per cohort. The reference also uses the vendored batch Pareto filter, dense closure and softmax during population inference. The public test only checks shapes. The runner deliberately ignores alternate executables and standalone predictions.

## Numerical work

The reference computes conditional integer lower bounds in postorder. Its compiled expansion charges only excess subtree costs, tracks route and repeated-ancestor masks, and bounds the number of additional routes by still-unseen sites. Dominance pruning is strict. Equal triples retain all distinct assignments. A tensor pass filters final triples and builds the site and carrier arrays. Fitting uses a three-coordinate simplex optimization with grouped multiplicities and analytic derivatives. The report uses five starting panels, constrained mass updates and residual-based exchanges in joint moment space. The six slots are shared by all four measurements. This is a sparse approximation, with no claim of globally optimal compression.

The grader uses a separate tree traversal, absolute conditional costs, route paths and online bins of surviving histories. It uses explicit scatter counts, independently implemented numerical scoring and a convexity check in the private audit. The two searches both use parsimony bounds. On the development and held-out cohorts the largest simplex first-order gaps were 1.10e-7 and 1.82e-7 respectively. Per-patient support ranged from 432 to 101,440 histories across the two suites. The median clone count was 19 on each. To check for shared errors, brute.py independently enumerated 35,448 assignments on 80 small trees, including 8,520 with temporal repeats. Both supports and the recurrence operator matched exactly. An early verifier implementation could count the arriving repeated edge as its own ancestor. The fix starts that walk at the parent and preceded the exhaustive comparison. All results below use the corrected walk.

## Deterministic ARM64 runs

The exact image tag is bmebench-a-bme-187-naturemethod-inferring-cancer-type:dev. run.sh builds the environment and runs each trial offline in a fresh auto-removed container with two CPUs, all four requested thread variables set to two and a 3 GiB memory and swap limit. The verifier pins numeric library calls to one thread. No GPU slot or compose file. The development seed is 519. The fresh suite uses 998173, changing only the seed in a temporary verifier mount. All clone trees, samples, branch lengths, priors and audit batches are regenerated from independent streams. The same distribution families apply. The final fresh run was held out during development.

Early 12-patient experiments had unstable margins. Each final cohort contains 24 patients. Preliminary 24-patient checks also showed variability in separate single-axis maxima. The final grading contract uses four pooled ceilings and one maximum over 12 cohort risks. Each cohort risk is an eighth norm of dimensionless errors, so any one component over its scale fails by itself. This also penalizes several simultaneous near-limit errors. The individual normalization constants are part of this one risk measure. No run-specific limits are used.

| Trial | Reward | Seconds | Cgroup peak GiB | 600 s / runtime |
|---|---:|---:|---:|---:|
| dev-A | 1.0 | 39.702 | 0.855 | 15.11× |
| dev-B | 1.0 | 35.056 | 0.779 | 17.12× |
| validation-A | 1.0 | 38.645 | 0.812 | 15.53× |
| validation-B | 1.0 | 43.252 | 0.828 | 13.87× |

dev-A and dev-B have identical result bytes with SHA-256 `e76bcdcbc288a32a791aeb99d4677b42c616af02d6b47300be6850f8fc6ab20d`.

validation-A and validation-B have identical result bytes with SHA-256 `2d5ecb3cb8cbc4fb2a7b81e05b9786007764cf35ed7a6f0648c5de75db680f07`.

## Continuous margins

Headroom is 100 × (limit − measured value) / limit. Each of the four pooled measurements is a mean of per-patient root errors, with equal cohort weights. The last row is the largest joint risk, checked separately in every cohort.

| Measurement | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| Origin | 0.066 | 0.0517610 | 21.57% | 0.0534417 | 19.03% |
| Seeding clone | 0.043 | 0.0337561 | 21.50% | 0.0348997 | 18.84% |
| Directed route | 0.057 | 0.0453211 | 20.49% | 0.0464559 | 18.50% |
| Carrier by destination | 0.0435 | 0.0342119 | 21.35% | 0.0341883 | 21.41% |
| Worst cohort risk | 1.0 | 0.7950373 | 20.50% | 0.8349774 | 16.50% |

## Exact and numerical invariants

| Check | Required | Dev | Fresh |
|---|---|---:|---:|
| Eligible labeled histories in reference population | All ties | 2349760 | 2430352 |
| Valid panels, root and witnesses, 1–6 unique histories, probability checks and five tensor certificates | 288 | 288 | 288 |
| Additional exact recurrence checks | 1,152 | 1,152 | 1,152 |
| Maximum calibration coordinate discrepancy | ≤0.0001 | 1.01e-14 | 2.51e-14 |
| Cohort risk checks passed | 12 | 12 | 12 |

Eligibility and count-based checks require zero violations. Calibration tolerance is a functional consistency check, separate from the five performance limits. The contract fixes the row order, units, endpoints, witness cutoff, primary site, tie multiplicities, simplex boundary, normalization and logarithm convention. No interpolation, padding, convolution windows, clock alignment or causal filtering applies.

## Controls

The standalone control installs the complete working answer in a separate directory. Its smoke passes there but the workspace still raises the starter error. The static solver uses full front recovery, fixed migration-first weights and the best six scores. The strong solver uses a compiled 8,192-state beam, conditional subtree minima, route coverage bounds, exact ancestral recurrences, deterministic randomized tie breaking and full Pareto filtering of finalists. It gets the same cohort fitting, biological rescoring, multi-start six-slot exchange and positive mass fitting as the reference. Truncation distorts multiplicities even when reported trees are individually valid.

| Control | Reward | Pooled origin | Seeder | Route | Carrier | Risk failures | Calibration failures | Patients off front |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | execution failed | — | — | — | — | — | — |
| standalone_bypass | 0.0 | execution failed | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 0.355029 | 0.222688 | 0.685733 | 0.413035 | 12 | 12 | 0 |
| strong_competent_baseline | 0.0 | 0.168351 | 0.076992 | 0.412774 | 0.146583 | 9 | 12 | 1 |

## Stress families and independent discrimination

The last column counts strong baseline raw cohort errors exceeding the respective risk scales. Two such violations suffice to establish failure on two axes independently of the pooled lock, the other errors or calibration.

| Family | Profile | Dev risk | Fresh risk | Strong risk | Axes over scale |
|---|---|---:|---:|---:|---:|
| 1 | Parallel repeated seeding | 0.63754 | 0.77051 | 1.25783 | 2 |
| 2 | Multisite co-observation with uneven priors | 0.65733 | 0.65098 | 0.65864 | 0 |
| 3 | Longer latent branches, concentrated tropism | 0.52484 | 0.60557 | 0.54372 | 0 |
| 4 | Serial descent with return witnesses | 0.54450 | 0.53000 | 3.82441 | 4 |
| 5 | Deep serial dissemination | 0.61756 | 0.61310 | 8.94661 | 4 |
| 6 | Divergent fan-out, diffuse tropism | 0.75792 | 0.72282 | 6.45640 | 4 |
| 7 | Serial shared-site expansions | 0.74943 | 0.74505 | 1.76087 | 2 |
| 8 | Five expansion hubs | 0.72312 | 0.83498 | 5.26154 | 4 |
| 9 | Multiple co-observed tips | 0.61132 | 0.59986 | 0.86286 | 0 |
| 10 | Branch gaps and competing tropism | 0.52926 | 0.48546 | 3.08700 | 3 |
| 11 | Serial cross-site mixtures | 0.79504 | 0.73392 | 2.07603 | 2 |
| 12 | Deep branching with primary returns | 0.61859 | 0.58830 | 11.35532 | 4 |

9 regimes fail on at least two individual scales. Actual frontier-agent performance remains untested. These mechanical controls establish discrimination against the implemented algorithms only.

Use run.sh build, then run.sh oracle followed by a result name and optional seed. Control names replace oracle. integrity.sh performs the independent checks. The retained logs record the reward, per-cohort errors, runtime and cgroup peak. No GPU compute or Harbor agent trial was used. The private source attribution and license must travel with the benchmark package.
