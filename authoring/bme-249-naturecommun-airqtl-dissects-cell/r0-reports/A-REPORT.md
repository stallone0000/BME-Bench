# Round 0 engineering report

## System and scope

This task estimates conditional cis dosage effects in paired cell states. See PROVENANCE.md for the full-text version, equation mapping and exact Git revision. The 12 synthetic cohorts each contain 4,096 local six-variant panels, 96–120 genotyped donors and two repeated-cell states. The task uses post-normalization log expression and tests fine-resolution inference under LD. It neither uses patient data nor asserts clinical validity. There is no GPU requirement.

The fixed bridge reads the protected Python prefixes and executes the original kinship.eigen and heritability.prod on every cohort. Counts scale the donor-state spectrum and the transformed product supplies the precision correction used for every subsequent dosage product. Both extensions are installed inside the corresponding upstream modules. A fresh process sees only projected Gram matrices, scores, energy and rank information for the second stage. The verifier stages only the two modules and the hashed bridge. Predictions from an unrelated script cannot enter grading. A separate integrity probe installed the oracle then replaced the protected product with an uncorrected return. It scored 0.0 before inference (altered_core.log). The smoke check returned (36, 2, 6). A separate expanded cell-space GLS comparison using a dense correlated group covariance, variable repeats and duplicate covariates gave the following discrepancies.

```
max abs gram/cross/energy [4.26325641e-14 3.81916720e-14 9.94759830e-14]
```

The reference estimates nonlinear quality effects from within-group variation, bounds extreme residuals, and estimates shared programs in paired covariance coordinates. It models shared and state-specific donor noise separately. It then integrates over competing null, one- and two-variant supports, two signs, four biological patterns and a grid of magnitudes. Each support uses the projected joint likelihood with variance integrated out. The outputs average effects over supports. The prior is a benchmark choice based on the described sparse architecture. It uses no locus labels, seeds or regime indices. Numerical tests measure effect recovery, null leakage and apparent differential regulation. A solver that merges both states suppresses real reversals. Weaker shrinkage can rescue low signal effects at the cost of more null leakage.

## Execution

Harbor 0.28.0 parsed task.toml. The runs used the requested ARM64 Docker image and tag with networking disabled, a 3 GiB cgroup cap, two CPUs and all four thread variables set to two. Scripts run and verify here record the commands. Build log is build.log. The grade script receives a different seed in its private container copy only for the stress suite. The first pilot stress seed 783164109 gave 0.0974644 worst reversal error against 0.110. At 0.115 the next calibration suite (2853533611) had 25.36% headroom on this one maximum. The final ceiling is 0.112, set before drawing the new independent seed. Both preliminary suites passed the final reward gates, though the first pilot would have only 12.98% margin at its worst reversal. The per-cohort maximum of this rare class has more sampling variability than the pooled scores. All other limits and oracle code remained unchanged. The final trials below are post-freeze runs, including the full verifier. Timings exclude image build. Headroom is 100 × (limit − measured) / limit. Each maximum gate is evaluated across the 12 cohort scores.

|Suite and run|Reward|Seconds|Peak MiB|Timeout multiple|
|---|---:|---:|---:|---:|
|dev 741092 run 1|1.0|23.999|732.70|25.0×|
|dev 741092 run 2|1.0|23.283|751.30|25.8×|
|fresh 2433393468 run 1|1.0|24.313|702.27|24.7×|
|fresh 2433393468 run 2|1.0|23.224|688.21|25.8×|

Both repetitions agreed exactly on all 60 reported cohort scores and summary rows within each suite. Discrete requirements have no percentage slack. Both cohort sets passed 12/12 interfaces and 60/60 individual error bounds on both runs, with five of five pooled gates met.

|Axis|Gate|Limit|Dev|Margin|Fresh|Margin|
|---|---|---:|---:|---:|---:|---:|
|shared|pool|0.136|0.11031645|18.88%|0.11075102|18.57%|
|shared|max|0.155|0.12531369|19.15%|0.12762433|17.66%|
|restricted|pool|0.11|0.08908778|19.01%|0.08892535|19.16%|
|restricted|max|0.124|0.09861727|20.47%|0.10240534|17.42%|
|reversed|pool|0.091|0.07425961|18.40%|0.07189435|21.00%|
|reversed|max|0.112|0.09196901|17.88%|0.09130471|18.48%|
|null|pool|0.0284|0.02302779|18.92%|0.02235381|21.29%|
|null|max|0.034|0.02733033|19.62%|0.02645323|22.20%|
|false difference|pool|0.0257|0.02075043|19.26%|0.02037209|20.73%|
|false difference|max|0.033|0.02615166|20.75%|0.02636347|20.11%|

## Controls

The standalone program fits paired donor ridge effects in a separate file. Like the untouched starter it fails the required prepare interface. The static implementation uses simple group means, linear quality adjustment, independent covariance and ridge. The strong solver uses the entire reference robust front end, joint generalized least squares with LD, gene-specific residual variance, full two-state sampling covariance per variant, and multivariate Gaussian spike-and-slab shrinkage with mixture weights fitted by 30 EM iterations. It models shared, restricted, opposing and null components. It does not jointly average over linked causal supports. This is a numerical control, not an actual frontier model trial.

|Control|Reward|Pooled failures|Cohorts over a ceiling|Cohorts over at least two|
|---|---:|---:|---:|---:|
|nop|0.0|interface failure|—|—|
|standalone_bypass|0.0|interface failure|—|—|
|decoupled_or_static|0.0|5/5|12/12|12/12|
|strong_competent_baseline|0.0|5/5|8/12|7/12|

|Control and gate|Shared|Restricted|Reversed|Null|False difference|
|---|---:|---:|---:|---:|---:|
|decoupled_or_static pool|0.20319608 | 0.18227693 | 0.19984434 | 0.16125292 | 0.20093586|
|decoupled_or_static max|0.21714974 | 0.19534304 | 0.21669228 | 0.17986033 | 0.21565553|
|strong_competent_baseline pool|0.15750750 | 0.12644066 | 0.10715819 | 0.02928668 | 0.02754632|
|strong_competent_baseline max|0.19906702 | 0.15544657 | 0.12991646 | 0.03679933 | 0.03767999|

|Index|Dominant stress|Strong solver ceiling failures|
|---:|---|---|
|0|paired reference|none|
|1|strong LD|shared, restricted, reversed, null|
|2|admixture|none|
|3|unequal state yield|none|
|4|many latent programs|none|
|5|extreme cells|shared, restricted, false difference|
|6|paired donor and state variation|shared, restricted, reversed, null|
|7|noisy linked multiple signals|shared, restricted, false difference|
|8|stratified state imbalance|restricted|
|9|low yield and high factor rank|shared, restricted, false difference|
|10|LD with extreme cells|shared, restricted, reversed, false difference|
|11|multiple signals and variable yield|shared, restricted|

Full precision logs are adjacent to this report. The contract pins axes, units, allele and state coding, contiguous half-open groups, nuisance rank tolerance, bounds, ties, class membership and averaging order. No clock, causal time window or spatial padding is involved. Anonymity applies to the task contents. Keep UPSTREAM-LICENSE with any redistribution of the full source package.
