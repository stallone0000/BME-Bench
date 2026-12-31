# Role A repair of the paired-state cis panel

## Finding and change

Role B's Round 1 Harbor receipt recorded 87/88 with a single failure at 392.66 MiB. Role C's earlier audit predates the sample-sheet changes. The current benchmark uses the six-regime, 24-cohort verifier. A local replay of asymmetric recovery cohort 3 (seed 20261433, 104 donors, 2560 genes, state totals 2066 and 469) reproduced 391.46 MiB in the original child. On the repaired path the same child peaked at 182.06 MiB and the parent at 208.58 MiB. With all 208 libraries at 32 cells the complete bridge used 250.44 MiB in the child and 239.95 MiB in the parent. This last probe tests shape and memory only.

Only `solution/prepare.py` changed in the task. Its per-cell float64 sum of squares no longer builds a full float64 copy. A single burst mask, within-library design and projection apply across the state. Robust fitting runs four bounded updates per 256-gene block. The fitted locations and scatter have only one column per library. The last partial block gets its actual gene weight. The maximum location difference on 36, 255, 256, 257, 513, 2560 and 4096 gene probes was 4.45e-16 or less. Scatter agreed exactly. The probes included tied minima and a single surviving cell.

## Scientific execution and integrity

The original count-scaled SVD in kinship.eigen and precision correction in heritability.prod match the pinned source in PROVENANCE.md. The first extension reconciles paired libraries against local dosage evidence with leave-one-donor-out predictions, estimates broad expression programs and accounts for the fixed count diagonal. The bridge projects the repeated-observation model against state intercepts and nuisance columns. A dense expanded-cell check agreed to within 1e-13 for the Gram matrices, cross products and energies. Only the projected statistics and degrees of freedom reach the second worker. Sparse model averaging weighs shared, restricted, reversed and null effects jointly across linked variants. The protected engine executed each kernel once per call for 31 evaluations in every oracle run.

The eight public hashes, three verifier files, inference extension and installer match the pre-repair snapshot. The scan covered all 14 files. No identifying strings, symlinks or archives were found. The existing contract fixes the true and nominal group axes, original count diagonal, half-open cell intervals, coded allele direction, tied variants, units and inclusive limits. No time grid applies. The public smoke result was (36, 2, 6). Harbor 0.28.0 parsed the CPU-only configuration. The post-repair runs used test.sh directly in offline ARM64 Docker with two CPUs, numerical thread caps of two and a 3 GiB cgroup limit. The RSS limit stayed at 384 MiB.

## Docker evidence

The maximum change among 144 unrounded errors from the pre-repair Harbor receipt was 3.136e-15. Repeated runs within each suite agreed exactly on all non-resource check records.

The development run uses Role B's frozen tests. Fresh changes only the seed base in a disposable container. Compound applies six additional private combinations to the same generator, with separate seeds and unchanged scoring. These pair linkage with quality drift, ancestry with shared swaps, unequal recovery with bursts, quality drift with heterogeneous noise, shared swaps with linkage, and variable precision with ancestry and depth. Cell noise is scaled by 1.14 and state noise by 0.78. These are supplemental experiments. The published suite retains its six original regime gates. Seeds use base + 100 × regime index + cohort index. All three sets are disjoint.

|Run|Base|Reward|Checks|Wall s|400 s / time|600 s / time|RSS MiB|RSS margin|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|dev1|20261230|1.0|88/88|178.993|2.23×|3.35×|257.40|32.97%|
|dev2|20261230|1.0|88/88|211.364|1.89×|2.84×|258.19|32.76%|
|fresh1|2103382406|1.0|88/88|183.563|2.18×|3.27×|231.44|39.73%|
|fresh2|2103382406|1.0|88/88|228.879|1.75×|2.62×|231.25|39.78%|
|compound1|3291770041|1.0|88/88|188.605|2.12×|3.18×|255.12|33.56%|
|compound2|3291770041|1.0|88/88|246.583|1.62×|2.43×|255.85|33.37%|
|affinity|2103382406|1.0|88/88|278.658|1.44×|2.15×|257.96|32.82%|

Accuracy headroom is 100 × (1 − error / limit). The table uses the unrounded four-cohort regime means before pooling or taking maxima. Each cell lists the error and the headroom. The published limits were kept fixed.

|Metric|Gate|Limit|Development|Fresh|Compound|
|---|---|---:|---:|---:|---:|
|Aligned location|pool|0.337|0.230974 (31.46%)|0.229524 (31.89%)|0.266770 (20.84%)|
|Aligned location|worst|0.434|0.271733 (37.39%)|0.265287 (38.87%)|0.308393 (28.94%)|
|Shared nonzero|pool|0.118|0.088696 (24.83%)|0.089315 (24.31%)|0.089377 (24.26%)|
|Shared nonzero|worst|0.127|0.092854 (26.89%)|0.092352 (27.28%)|0.090812 (28.49%)|
|Restricted to one state|pool|0.083|0.056497 (31.93%)|0.056734 (31.65%)|0.061362 (26.07%)|
|Restricted to one state|worst|0.094|0.058848 (37.40%)|0.059235 (36.98%)|0.067252 (28.46%)|
|Reversed|pool|0.0645|0.049455 (23.33%)|0.049698 (22.95%)|0.051320 (20.43%)|
|Reversed|worst|0.07|0.055842 (20.23%)|0.054712 (21.84%)|0.056843 (18.80%)|
|Null in both states|pool|0.0195|0.015631 (19.84%)|0.015636 (19.82%)|0.016572 (15.02%)|
|Null in both states|worst|0.024|0.017171 (28.46%)|0.016814 (29.94%)|0.017717 (26.18%)|
|Spurious state difference|pool|0.0122|0.006136 (49.71%)|0.006386 (47.66%)|0.006541 (46.38%)|
|Spurious state difference|worst|0.0161|0.007349 (54.36%)|0.007899 (50.94%)|0.008338 (48.21%)|

All oracle runs passed integrity and engine tracing (7/7), interface and edge probes (4/4), invariances (3/3), six regime families (60/60), aggregate accuracy (12/12) and resources (2/2). The repeat maximum change was zero against 1e-9. Permutation and allele-recoding RMS were below 2e-15 against 0.005. Isolated inference had correlation 0.974 and null RMS 0.0303.

## Controls on the frozen suite

The upgraded control in a-controls/pair.py received the same memory repair. It matches across states and selects the manifest with stronger aggregate cis evidence. It uses the archived winner's adaptive joint estimator but lacks the iterative donor correction needed when both manifests share errors. The static estimator uses quality adjustment and joint ridge. The standalone prediction passed smoke before the protected bridge check rejected it. The untouched starter raised at the extension point. The archived winner is replayed unchanged.

|Control|Reward|Checks|Missed axes by regime in contract order|Aggregate failures|Wall s|RSS MiB|
|---|---:|---:|---|---:|---:|---:|
|nop|0.0|8/39|n/a|n/a|29.715|169.64|
|standalone_bypass|0.0|7/8|n/a|n/a|0.004|54.64|
|decoupled_or_static|0.0|40/88|6, 6, 6, 6, 6, 6|12/12|52.930|257.16|
|strong_competent_baseline|0.0|56/88|4, 4, 4, 4, 4, 4|8/12|166.038|256.58|
|r0_winner|0.0|48/88|5, 5, 5, 5, 5, 5|10/12|307.738|257.36|

|Strong baseline metric|Pooled error|Worst regime error|
|---|---:|---:|
|Aligned location|0.958257|1.269135|
|Shared nonzero|0.310970|0.337046|
|Restricted to one state|0.196615|0.213855|
|Reversed|0.241355|0.270205|
|Null in both states|0.011317|0.015706|
|Spurious state difference|0.009403|0.010892|

## Interpretation

The fresh sample has 19.82% headroom on pooled null effects, 21.84% on worst reversals and 22.95% on pooled reversals. The independent compound sample additionally puts pooled location in range (20.84%), with 18.80% and 20.43% on reversal and 15.02% on pooled null effects. These are measured margins. Other gates are looser, especially spurious differences. The historical author calibration in repair/A-REPORT.before.md used a different generator. Its 16.63–21.42% range across every accuracy gate does not describe the frozen Role B verifier. The repair preserves the published task and independent grader without retuning thresholds or selecting seeds for favorable margins.

The additional affinity run repeated fresh on CPUs 15 and 16 with the same two-CPU limit. Timings on this shared host did not establish the requested 4× reserve. The host was CPU saturated during verification (see repair/load.log). The measurements include generation, worker startup, probes and scoring. No wall limit, CPU share, timeout, RSS measurement or verifier assertion was relaxed. An independent timing measurement under normal contention is warranted at the next blind review.

## Reproduction

Build environment/ with the tag `bmebench-a-bme-249-naturecommun-airqtl-dissects-cell:dev`. From repair/ run `./grade oracle dev1`, `./grade oracle fresh1 "$(cat fresh.seed)"` and `./grade oracle compound1 "$(cat compound.seed)" compound`. Repeat with output names ending in 2. For each control supply the table name as both arguments. Use `python3 -B check.py` for an offline audit. Run `./reproduce` for focused regression probes and `AFFINITY=15,16 ./grade oracle affinity "$(cat fresh.seed)"` for the timing diagnostic. The log files include reward.txt on their last line. The corresponding JSON files contain the raw verifier records. See before.log, after.log, regression.log and harbor-before.json for the original defect and regression evidence. The earlier Role A report and status are archived in repair/. B and C records remain independent.
