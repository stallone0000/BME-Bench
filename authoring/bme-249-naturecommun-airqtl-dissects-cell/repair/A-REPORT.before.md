# Role A engineering report, Round 1

## Scope and grounding

The task estimates signed joint cis effects from repeated single-cell measurements in two states. Both upstream functions remain byte-for-byte excerpts from the checked-out revision in PROVENANCE.md. The fixed bridge uses count-scaled kinship decomposition and the projected product for every gene. A dense expanded-cell reference agreed within 1e-13 on Gram, score and energy (r1/engine.log). The small public shape check returned (36, 2, 6). The anonymized task tree contains no added assets. Harbor 0.28.0 parsed the configuration. Runs below used the actual test.sh in ARM64 Docker. Harbor orchestration and independent blind validation remain with Role B.

The simulated sample-sheet corruption and the alignment target are benchmark extensions. No real donor identity is involved. Whole expression libraries, their depths and their quality values move together. Independently wrong manifests can disagree across states. A shared sample-sheet error can leave a pair internally consistent and still point to the wrong genotype. The states exchange which manifest is more reliable. Within each regime four independent cohorts combine different donor counts with these two orientations. The regimes stress high linkage, clustered ancestry, imbalanced recovery, quality drift with bursts, shared mislabeling, and heterogeneous precision with collinearity. Each cohort has 2,560 genes. There are 61,440 gene panels per suite.

The first output is measured against the true donor-aligned pre-technical expression after removal of gene-state offsets. Removing all donor variation at this point destroys the location target. Downstream, the nuisance model must account for variation that belongs in the location target but would bias conditional effects. Shrinking estimates protects nulls and suppresses spurious state differences at the expense of real associations. Pool and maximum regime errors are measured separately on all six axes. Determinism, permutation, orientation, staging, protected prefixes and isolated interfaces are additional checks.

## Reference and control design

The reference uses robust within-library regression, residual transcriptome matching across states, then iterative one-to-one assignment against the genotype panel. Both sum and difference expressions provide local cis evidence after population correction. The assignment subtracts each donor's own contribution from every candidate prediction. Otherwise a mismatched library could supply evidence for its own incorrect slot. The working covariance accounts for the engine retaining the original count diagonal. Only the projected statistics pass into sparse model averaging over joint effect configurations. Neither extension accesses hidden labels, regimes or seeds.

The archived trial ending iXErdz5 provided all four editing commands. The replay in a-controls/r0_winner reconstructs both final modules including the post-smoke fixes. The archived verifier scored 37/37 with 1.0 and matched all 60 original numerical outcomes exactly (r1/original-winner.json, r1/replay-r0.log). Round 1 preserves the signatures, bridge, protected kernels and output shapes. The same winning files ran unchanged.

The upgraded baseline uses the reference's burst handling, robust nonlinear adjustment, paired residual matching, corrected precision and program estimation. It chooses the more reliable manifest by aggregate cis evidence and uses the winner's adaptive sparse joint effect estimator. It cannot reconcile shared identity errors through that choice alone. The static control uses quality covariates, fixed covariance and joint ridge. The standalone control routes evaluation through a working direct ridge predictor, runs smoke and fails the protected driver check. The untouched starter raises at the extension points.

|Control|Reward|Checks passed|Regimes failed|Accuracy gates failed|
|---|---:|---:|---:|---:|
|r0_winner|0.0|41/57|6/6|10/12|
|strong_competent_baseline|0.0|41/57|6/6|10/12|
|decoupled_or_static|0.0|39/57|6/6|12/12|
|standalone_bypass|0.0|5/7|n/a|n/a|
|nop|0.0|8/38|n/a|n/a|

The three numerical controls completed all cohorts and passed the two resource checks. Even if location were omitted, the replay and upgraded baseline each exceed all eight shared, restricted, reversed and false-difference limits. The winner suppresses null effects by losing most true signal. Its pooled reversal error is 0.352733 against 0.0645. The driver replacement and unimplemented starter fail before a numerical score can be computed.

## Calibration and validation

Earlier 12-cohort pilots are retained separately from final measurements. Two pilot suites used base seeds 5290163 and 83297144. Additional runs with 2668007896, 6089305 and 3930363252 all earned 1.0. Their margins fell outside the desired band, including 24.4% on false differences and a later 6.4% worst false-difference margin. Two-cohort maxima were sensitive to sparse false discoveries. The final suite doubles replication and keeps independent false-difference and null locks. Each suite uses base offsets 0 through 11 and repeats these offsets at base + 78006981. The first two pilots form the development set. A 24-cohort calibration with base 591385464 earned 1.0 with 25.7% worst-null headroom. We tightened the null pool and maximum limits to 0.0195 and 0.0240 before fresh validation. The final validation base was drawn using system randomness after hashing the task. Only the base in the private container copy changes. Earlier pilots were calibration data. Headroom percentages describe these measured suites and are not a guarantee for arbitrary new simulations.

|Run|Base|Reward|Checks|Seconds|400 s / time|Peak MiB|RSS margin|
|---|---:|---:|---:|---:|---:|---:|---:|
|dev1|5290163|1.0|57/57|84.22|4.75×|310.6|19.11%|
|dev2|5290163|1.0|57/57|94.47|4.23×|310.39|19.17%|
|fresh1|3261301177|1.0|57/57|78.42|5.10×|308.12|19.76%|
|fresh2|3261301177|1.0|57/57|90.7|4.41×|307.78|19.85%|

The two runs of each suite match exactly on all 144 unrounded cohort errors. Wall time includes probes and generation. RSS uses the larger of parent and child peak RSS. Margins equal 100 × (1 − measured / limit). Values below are rounded for display.

|Metric|Limit|Dev|Margin|Fresh|Margin|Winner|Upgraded|
|---|---:|---:|---:|---:|---:|---:|---:|
|location pool|0.337|0.271225|19.52%|0.271284|19.50%|1.092985|0.918698|
|location worst|0.434|0.351244|19.07%|0.352945|18.68%|1.299670|1.037620|
|shared pool|0.118|0.094944|19.54%|0.095171|19.35%|0.355003|0.322110|
|shared worst|0.127|0.101146|20.36%|0.104016|18.10%|0.378358|0.348193|
|restricted pool|0.083|0.066593|19.77%|0.066587|19.78%|0.252717|0.216082|
|restricted worst|0.094|0.075257|19.94%|0.074658|20.58%|0.265466|0.234267|
|reversed pool|0.0645|0.051827|19.65%|0.052636|18.39%|0.352733|0.266785|
|reversed worst|0.07|0.056009|19.99%|0.055009|21.42%|0.368878|0.292252|
|null pool|0.0195|0.015799|18.98%|0.015818|18.88%|0.014869|0.016764|
|null worst|0.024|0.019832|17.37%|0.020009|16.63%|0.016053|0.019907|
|spurious pool|0.0122|0.009872|19.08%|0.009773|19.89%|0.043968|0.020605|
|spurious worst|0.0161|0.012692|21.17%|0.012908|19.83%|0.052972|0.024991|

## Reproduction

The private directory r1 contains frozen.sha256, build.log, fresh.seed, full per-run logs and JSON, run, grade, and check.py. Build the task environment using the exact tag bmebench-a-bme-249-naturecommun-airqtl-dissects-cell:r1. From r1 run ./grade oracle dev1 and ./grade oracle fresh1 "$(cat fresh.seed)" with new output names for repeats. For a control pass its table name as the first argument and the desired output stem as the second. The launcher disables networking, uses two CPUs, caps all four numerical thread settings at two, applies a 3 GiB container cap, and removes its named container on exit. The scored peak RSS gate is much smaller. Run python3 check.py to audit the stored evidence. The public file hashes are in PUBLIC-HANDOFF.md. The old B and C reports and top-level historical logs refer to Round 0. Use r1 for current evidence.
