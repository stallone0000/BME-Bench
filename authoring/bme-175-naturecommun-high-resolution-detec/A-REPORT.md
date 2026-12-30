# Role A repair and verification

## Scope and source

The task starts with mappability-adjusted expected depth, observed depth and locally phased allelic pileups. Each synthetic autosome has 1,280 bins of 50 kb and 144 cells in 18 lineages. A full suite contains 36 panels, or 6,635,520 cell-bins. The read-only upstream revision, full-text crosswalk, preprint distinction and source notice are in PROVENANCE.md and THIRD-PARTY-NOTICE. The computation uses CPU only. It evaluates synthetic inference and makes no claim about patient outcomes.

The upstream prep_input_table computes total, folded fraction, read counts and depth ratio. The new front end consumes those columns. The upstream pairsum constructs the seven dosage candidates. Batched infer_ploidy normalizes evidence over all dosage and suppression hypotheses. The second stage infers the copy-number path and merge_adjacent_bins exports maximal runs. The verifier checks protected source hashes, loads only those three modules, interleaves evidence calls and challenges the segmentation function independently. The standalone control runs its own smoke successfully outside those modules and earns zero in the unchanged workspace.

## What changed

* A two-way robust fit uses approximately balanced, depth-consistent observations to anchor library and locus offsets. The variance contains estimated offset uncertainty. A Laplace approximation integrates over log-scale amplification in the Poisson likelihood. Orientation-marginalized beta-binomial evidence handles either phase and vanishes for absent reads.
* The latent process has one neutral state and three duration states per alteration, crossed with three amplification states. Each panel gets three forward and backward updates. Counts of starts estimate event intensity and the distribution of dosage pairs. Mature occupancy estimates tract duration beyond the two compulsory initial bins. Expected amplification transitions estimate dropout entry and recovery. Both chromosome ends permit events, while only mature events can reach the final bin.
* Relatives provide leave-one-out state and boundary support. An extra short-tract proposal pass recovers shared signals too weak to make a private call. Its output affects peer support only. The per-tract contribution to emission odds is bounded, so support cannot compound indefinitely with length. A final joint pass and constrained posterior-risk decoder select legal runs without a positive altered-state offset.
* The independent generator, default seeds, original 89 checks, matching and counting rules are unchanged. The verifier records a SHA-256 digest of decoded prediction matrices in panel order to check repeatability. All ten numerical limits were tightened together in the contract and scorer. The contract also specifies interface probes and clarifies the regime aggregation and missing observations.

## Independent checks

An explicit enumeration of 44,469 joint paths on a six-bin chromosome reproduced the dosage and entry posteriors and dropout transition counts with maximum absolute discrepancy below 5e-15. A separate set-based audit passed 447 metric comparisons and rejected two illegal partitions. See repair/check_smoother.py, repair/audit_metrics.py and their logs. Structural, isolation and determinism checks are binary and allow zero failures.

The 12 graded regimes cover mixed lengths, prolonged dropout, shared locus waves, depth-ambiguous dosages, focal and terminal events, sparse coverage, heterogeneous scatter, allelic deserts, assignment error, subclonal conflict, library and burden shifts, and combined stress. Private and shared misses, false discoveries, altered-bin errors and breakpoint symmetric differences are ratios of summed counts. Each regime has a separate ceiling on every error. The published pooled limits and the largest rate for each common regime ceiling are the binding comparisons. All margins below use 100 × (1 − error / limit).

## Docker verification

The ARM64 dev image was built from the authorized base. check.sh runs the installed solution and test.sh with Docker networking disabled, two CPUs and 3 GiB of memory including swap. Each run uses a new disposable container. Time includes the full verifier workload. The digest covers all 36 decoded integer matrices in order.

The independent verifier supplied by Role B is now the development suite. Its base seed is 739103. The smaller-subclone suite (file label fresh) uses base seed 22015439 and restricts shared events to three through six carriers, preserving any narrower existing range. This challenges transfer to smaller subclones. The blind suite uses base seed 9502373 with the unmodified regime definitions and was drawn after freezing the caller. The final holdout, base seed 48192733, was first drawn after freezing both the caller and thresholds. Two other seed sets provided calibration checks. All suites add 10007 times the zero-based regime index and 991 times the zero-based panel index. Only a private copy of the generator is modified. The exact changes appear in check.sh and repair/stress.py.

| Suite | Repeat | Checks | Reward | Seconds | RSS MiB | Cgroup peak MiB | Prediction SHA-256 |
|---|---|---|---|---|---|---|---|
| dev | 1 | 89/89 | 1.0 | 52.44 | 493.09 | 479.2 | `bf3705c7eee8d45acd28aee2b78241a11f33f6e16cf7de4842123b7fd2b449a9` |
| dev | 2 | 89/89 | 1.0 | 55.552 | 492.6 | 479.2 | `bf3705c7eee8d45acd28aee2b78241a11f33f6e16cf7de4842123b7fd2b449a9` |
| fresh | 1 | 89/89 | 1.0 | 49.054 | 492.31 | 478.8 | `50e2a3ce94794aa580ac7d48a5ffde9b9198a2686eb1a39dfff9e42f45588482` |
| fresh | 2 | 89/89 | 1.0 | 50.04 | 493.02 | 478.9 | `50e2a3ce94794aa580ac7d48a5ffde9b9198a2686eb1a39dfff9e42f45588482` |
| blind | 1 | 89/89 | 1.0 | 61.938 | 492.64 | 480.4 | `ac800d0c05b8f9d171a64f7a0ccdca2d4d88e15db7e49802381ac522c43e4381` |
| blind | 2 | 89/89 | 1.0 | 52.535 | 491.94 | 480.3 | `ac800d0c05b8f9d171a64f7a0ccdca2d4d88e15db7e49802381ac522c43e4381` |
| holdout | 1 | 89/89 | 1.0 | 39.282 | 492.52 | 479.4 | `350a74f71da8e9a8c662cb65319880a778eb476fab3e00dcfab5e6446432bc13` |
| holdout | 2 | 89/89 | 1.0 | 43.776 | 492.61 | 479.3 | `350a74f71da8e9a8c662cb65319880a778eb476fab3e00dcfab5e6446432bc13` |

The 600 s timeout is 9.7× the longest direct verification. The single public smoke check passed with the installed reference.

## Headroom

Each limit binds most tightly on the largest observed error across the six full suites. Per-suite values follow. Margins above 28% occur on easier individual draws, especially shared-event misses when few carriers are missed. No pooled or regime ceiling has more than 28% margin at the largest measured error.

| Lock | Metric | Ceiling | Largest rate | Margin |
|---|---|---|---|---|
| Pooled | Private miss | 0.1560 | 0.126575 | 18.86% |
| Pooled | Shared miss | 0.0294 | 0.024185 | 17.74% |
| Pooled | False discovery | 0.0480 | 0.038937 | 18.88% |
| Pooled | Altered-bin error | 0.0265 | 0.021480 | 18.94% |
| Pooled | Breakpoint error | 0.1495 | 0.122548 | 18.03% |
| Worst regime | Private miss | 0.2380 | 0.191429 | 19.57% |
| Worst regime | Shared miss | 0.0820 | 0.066918 | 18.39% |
| Worst regime | False discovery | 0.0775 | 0.063275 | 18.35% |
| Worst regime | Altered-bin error | 0.0540 | 0.043450 | 19.54% |
| Worst regime | Breakpoint error | 0.2010 | 0.162555 | 19.13% |

### Repeated suites

| Lock | Metric | Ceiling | Development | Margin | Subclones | Margin | Blind | Margin |
|---|---|---|---|---|---|---|---|---|
| Pooled | Private miss | 0.1560 | 0.125224 | 19.73% | 0.126575 | 18.86% | 0.121820 | 21.91% |
| Pooled | Shared miss | 0.0294 | 0.022281 | 24.21% | 0.024185 | 17.74% | 0.018017 | 38.72% |
| Pooled | False discovery | 0.0480 | 0.038937 | 18.88% | 0.037801 | 21.25% | 0.037997 | 20.84% |
| Pooled | Altered-bin error | 0.0265 | 0.021480 | 18.94% | 0.021243 | 19.84% | 0.019284 | 27.23% |
| Pooled | Breakpoint error | 0.1495 | 0.118396 | 20.81% | 0.122548 | 18.03% | 0.113736 | 23.92% |
| Worst regime | Private miss | 0.2380 | 0.191092 | 19.71% | 0.191429 | 19.57% | 0.170697 | 28.28% |
| Worst regime | Shared miss | 0.0820 | 0.066918 | 18.39% | 0.048485 | 40.87% | 0.051257 | 37.49% |
| Worst regime | False discovery | 0.0775 | 0.059322 | 23.46% | 0.054545 | 29.62% | 0.063275 | 18.35% |
| Worst regime | Altered-bin error | 0.0540 | 0.043450 | 19.54% | 0.032329 | 40.13% | 0.031304 | 42.03% |
| Worst regime | Breakpoint error | 0.2010 | 0.160443 | 20.18% | 0.157862 | 21.46% | 0.149009 | 25.87% |

### Final holdout after calibration

| Lock | Metric | Ceiling | Rate | Margin |
|---|---|---|---|---|
| Pooled | Private miss | 0.1560 | 0.122296 | 21.61% |
| Pooled | Shared miss | 0.0294 | 0.015666 | 46.71% |
| Pooled | False discovery | 0.0480 | 0.034827 | 27.44% |
| Pooled | Altered-bin error | 0.0265 | 0.018211 | 31.28% |
| Pooled | Breakpoint error | 0.1495 | 0.116294 | 22.21% |
| Worst regime | Private miss | 0.2380 | 0.178003 | 25.21% |
| Worst regime | Shared miss | 0.0820 | 0.029879 | 63.56% |
| Worst regime | False discovery | 0.0775 | 0.048325 | 37.65% |
| Worst regime | Altered-bin error | 0.0540 | 0.031623 | 41.44% |
| Worst regime | Breakpoint error | 0.2010 | 0.160097 | 20.35% |

### All regime margins

| Suite | Regime | Private miss | Shared miss | False discovery | Altered-bin error | Breakpoint error |
|---|---|---|---|---|---|---|
| Dev | R01 | 39.88% | 84.83% | 43.66% | 66.80% | 45.74% |
| Dev | R02 | 46.85% | 91.95% | 62.41% | 69.17% | 48.79% |
| Dev | R03 | 49.68% | 72.20% | 54.29% | 60.31% | 36.17% |
| Dev | R04 | 66.83% | 69.77% | 71.15% | 70.58% | 52.27% |
| Dev | R05 | 56.56% | 89.98% | 64.22% | 73.37% | 63.22% |
| Dev | R06 | 40.97% | 68.41% | 32.73% | 61.22% | 24.10% |
| Dev | R07 | 25.54% | 83.39% | 46.77% | 55.65% | 33.34% |
| Dev | R08 | 44.97% | 18.39% | 23.46% | 19.54% | 33.34% |
| Dev | R09 | 52.30% | 85.28% | 49.67% | 64.26% | 42.50% |
| Dev | R10 | 50.27% | 85.43% | 48.80% | 64.46% | 42.98% |
| Dev | R11 | 64.54% | 83.44% | 64.17% | 75.88% | 44.61% |
| Dev | R12 | 19.71% | 33.30% | 24.44% | 33.90% | 20.18% |
| Subclones | R01 | 54.14% | 46.54% | 57.84% | 64.43% | 42.66% |
| Subclones | R02 | 38.11% | 89.42% | 38.12% | 63.82% | 42.62% |
| Subclones | R03 | 50.00% | 84.24% | 67.01% | 66.69% | 42.19% |
| Subclones | R04 | 55.60% | 62.75% | 53.70% | 62.46% | 53.06% |
| Subclones | R05 | 50.12% | 94.90% | 62.36% | 67.12% | 57.47% |
| Subclones | R06 | 34.67% | 64.82% | 43.82% | 52.29% | 25.06% |
| Subclones | R07 | 38.51% | 76.72% | 48.03% | 56.15% | 32.47% |
| Subclones | R08 | 51.96% | 50.52% | 45.57% | 52.51% | 39.48% |
| Subclones | R09 | 45.47% | 73.15% | 50.00% | 65.02% | 37.17% |
| Subclones | R10 | 53.79% | 60.62% | 45.75% | 63.04% | 37.08% |
| Subclones | R11 | 61.14% | 94.92% | 66.25% | 72.20% | 38.66% |
| Subclones | R12 | 19.57% | 40.87% | 29.62% | 40.13% | 21.46% |
| Blind | R01 | 58.18% | 85.21% | 65.50% | 76.58% | 52.65% |
| Blind | R02 | 44.41% | 81.43% | 39.85% | 67.56% | 46.01% |
| Blind | R03 | 48.36% | 73.22% | 46.80% | 60.05% | 37.91% |
| Blind | R04 | 69.67% | 83.50% | 66.74% | 75.00% | 55.82% |
| Blind | R05 | 56.42% | 100.00% | 61.87% | 72.40% | 64.76% |
| Blind | R06 | 36.36% | 70.49% | 49.06% | 54.87% | 25.87% |
| Blind | R07 | 36.16% | 84.03% | 51.18% | 62.58% | 30.42% |
| Blind | R08 | 36.03% | 37.49% | 18.35% | 42.03% | 36.42% |
| Blind | R09 | 54.42% | 95.48% | 61.87% | 75.01% | 51.85% |
| Blind | R10 | 44.09% | 73.46% | 56.75% | 63.72% | 41.59% |
| Blind | R11 | 64.42% | 90.25% | 55.25% | 73.68% | 45.60% |
| Blind | R12 | 28.28% | 48.77% | 32.34% | 42.40% | 27.30% |
| Holdout | R01 | 66.74% | 96.56% | 71.23% | 78.50% | 55.15% |
| Holdout | R02 | 43.15% | 90.74% | 49.69% | 68.66% | 49.93% |
| Holdout | R03 | 46.76% | 63.56% | 49.96% | 60.97% | 36.55% |
| Holdout | R04 | 73.02% | 87.19% | 79.96% | 81.68% | 61.65% |
| Holdout | R05 | 48.89% | 89.90% | 59.39% | 71.52% | 60.70% |
| Holdout | R06 | 42.00% | 75.80% | 43.48% | 63.34% | 28.99% |
| Holdout | R07 | 41.77% | 82.41% | 54.19% | 61.97% | 37.95% |
| Holdout | R08 | 36.01% | 73.11% | 43.46% | 59.18% | 38.58% |
| Holdout | R09 | 45.45% | 81.24% | 57.67% | 67.95% | 35.92% |
| Holdout | R10 | 51.09% | 68.76% | 57.38% | 63.78% | 39.23% |
| Holdout | R11 | 57.79% | 87.89% | 54.49% | 72.29% | 38.91% |
| Holdout | R12 | 25.21% | 66.09% | 37.65% | 41.44% | 20.35% |

### Additional seed checks

Four additional full-suite draws keep the original carrier distributions. A preliminary single-scale proposal failed the shared-miss lock on seed 31796281. The initial multiscale proposal reduced that worst error from 0.13436 to 0.09231. In a further smaller-subclone experiment (seed 22015439), shared misses reached 0.03406 against a preliminary 0.033 pooled limit. More sensitive peer weighting then reduced them to 0.02419. This panel set was used for development before the final replay. On seed 69583921 an initial 0.072 false-discovery ceiling gave 14.02% worst headroom, which motivated the final calibration. All draws are retained below. Following the blind draw we adjusted the regime false-discovery ceiling from 0.076 to 0.0775 and the pooled breakpoint ceiling from 0.150 to 0.1495. The original limits were 0.181 and 0.265 respectively. Seed 9502373 was first evaluated after the caller was frozen. These checks capture seed variability, including large margins on easier draws.

| Seed | Lock | Private miss | Shared miss | False discovery | Altered-bin error | Breakpoint error |
|---|---|---|---|---|---|---|
| 31796281 | Pooled | 0.119030 | 0.019154 | 0.036357 | 0.020246 | 0.118242 |
| 31796281 | Worst regime | 0.164948 | 0.059487 | 0.061947 | 0.036735 | 0.162555 |
| 69583921 | Pooled | 0.121983 | 0.015489 | 0.037500 | 0.019306 | 0.115980 |
| 69583921 | Worst regime | 0.168813 | 0.041339 | 0.062772 | 0.029395 | 0.158392 |
| 9502373 | Pooled | 0.121820 | 0.018017 | 0.037997 | 0.019284 | 0.113736 |
| 9502373 | Worst regime | 0.170697 | 0.051257 | 0.063275 | 0.031304 | 0.149009 |
| 48192733 | Pooled | 0.122296 | 0.015666 | 0.034827 | 0.018211 | 0.116294 |
| 48192733 | Worst regime | 0.178003 | 0.029879 | 0.048325 | 0.031623 | 0.160097 |

### Panel adaptation

The first panel in each example was refit from its observations and supplied QC fields. Dropout values compare the simulator settings with posterior transition estimates. Event rates compare observed truth starts per available background opportunity (including the left edge) with the fitted entry probability. Durations are means in bins. These estimates are diagnostics only. See repair/fit_check.py.

| Panel | Dropout entry | Fit | Dropout duration | Fit | Event entry | Fit | Event duration | Fit |
|---|---|---|---|---|---|---|---|---|
| R01 | 0.00800 | 0.00801 | 3.50000 | 3.58771 | 0.00330 | 0.00317 | 21.32746 | 22.15130 |
| R02 | 0.01600 | 0.01573 | 7.50000 | 7.36230 | 0.00334 | 0.00314 | 20.50780 | 21.49938 |
| R05 | 0.00800 | 0.00810 | 3.50000 | 3.55272 | 0.00348 | 0.00335 | 16.01645 | 16.54482 |
| R11 | 0.00900 | 0.00889 | 4.50000 | 4.59336 | 0.00499 | 0.00487 | 23.53155 | 24.02696 |
| R12 | 0.01300 | 0.01295 | 6.00000 | 6.14599 | 0.00325 | 0.00322 | 22.47764 | 22.75594 |

### Single-factor regressions

These are new diagnostic panels, three per row, generated with regression.py. They approximate the reported counterexamples. They are separate from the 36-panel grading suites.

| Conditions | Private miss | Shared miss | False discovery | Altered-bin error | Breakpoint error |
|---|---|---|---|---|---|
| 3–18 bins, mean dropout 2.4 | 0.069159 | 0.003388 | 0.047776 | 0.030505 | 0.119536 |
| 25–78 bins, mean dropout 2.4 | 0.002773 | 0.000000 | 0.010591 | 0.003795 | 0.111515 |
| 3–18 bins, mean dropout 7 | 0.084030 | 0.017160 | 0.057680 | 0.038290 | 0.121685 |
| Sparse 3–18 bins, mean dropout 2.4 | 0.105900 | 0.020362 | 0.050973 | 0.046351 | 0.145631 |

## Wrong controls

Every control runs through the same verifier. The untouched and standalone submissions fail when the protected pipeline encounters an unimplemented stage. The static control combines per-bin likelihoods with fixed weights and enforces the legal duration and gap rules. The strong control installs the exact two editable sections of Role B’s independent solver. It uses median polish, folded beta-binomial evidence, a 21-state duration and dropout Viterbi decoder and a second pass with sibling support. No artifacts or labels are provided to any solver.

| Suite | Control | Reward | Passed | Regimes failing | Regimes failing ≥2 axes | Pooled failures |
|---|---|---|---|---|---|---|
| dev | nop | 0.0 | 2/4 | n/a | n/a | n/a |
| dev | standalone_bypass | 0.0 | 2/4 | n/a | n/a | n/a |
| dev | decoupled_or_static | 0.0 | 24/89 | 12 | 12 | 5 |
| dev | strong_competent_baseline | 0.0 | 51/89 | 11 | 10 | 5 |
| fresh | strong_competent_baseline | 0.0 | 53/89 | 12 | 10 | 5 |

### Strong baseline per regime

| Suite | Regime | Private miss | Shared miss | False discovery | Altered-bin error | Breakpoint error |
|---|---|---|---|---|---|---|
| dev | R01 | 0.20597 | **0.19043** | 0.03706 | 0.05148 | **0.20605** |
| dev | R02 | 0.20181 | **0.16792** | **0.09776** | **0.06066** | **0.22763** |
| dev | R03 | 0.18351 | **0.14172** | 0.04791 | 0.05236 | **0.20692** |
| dev | R04 | 0.12848 | 0.05910 | 0.05832 | 0.03012 | 0.15302 |
| dev | R05 | 0.19907 | **0.16516** | 0.02602 | **0.05931** | 0.15998 |
| dev | R06 | 0.20997 | **0.15648** | 0.06438 | **0.05836** | **0.25484** |
| dev | R07 | **0.24684** | **0.12354** | 0.06135 | **0.05542** | **0.23795** |
| dev | R08 | 0.22342 | **0.22432** | **0.08356** | **0.08550** | **0.23609** |
| dev | R09 | 0.18974 | **0.15594** | 0.07167 | **0.05488** | **0.21140** |
| dev | R10 | 0.20346 | **0.18350** | 0.07339 | **0.06948** | **0.21320** |
| dev | R11 | 0.16972 | **0.11881** | 0.06692 | 0.04248 | 0.19804 |
| dev | R12 | **0.28305** | **0.18369** | **0.12838** | **0.08564** | **0.28688** |
| dev | All | **0.20237** | **0.15448** | **0.06797** | **0.05791** | **0.21444** |
| fresh | R01 | 0.17978 | **0.16706** | 0.05452 | 0.04622 | **0.20885** |
| fresh | R02 | 0.22636 | **0.10657** | **0.12795** | **0.06073** | **0.22894** |
| fresh | R03 | 0.18702 | **0.13631** | 0.06245 | 0.04538 | **0.21377** |
| fresh | R04 | 0.15300 | **0.09389** | 0.07019 | 0.04251 | 0.17238 |
| fresh | R05 | 0.20244 | **0.14854** | 0.02832 | **0.05700** | 0.17688 |
| fresh | R06 | 0.22866 | **0.15986** | 0.07521 | **0.05653** | **0.25897** |
| fresh | R07 | 0.20732 | **0.13484** | 0.07504 | 0.05109 | **0.22868** |
| fresh | R08 | 0.17988 | **0.18735** | **0.08757** | **0.06305** | **0.21453** |
| fresh | R09 | 0.20000 | **0.11356** | 0.06323 | 0.04879 | **0.20625** |
| fresh | R10 | 0.19182 | **0.12917** | 0.07152 | **0.05867** | **0.21095** |
| fresh | R11 | 0.16772 | **0.09242** | 0.05461 | 0.04320 | 0.18939 |
| fresh | R12 | **0.28714** | **0.21414** | **0.13716** | **0.08971** | **0.29650** |
| fresh | All | **0.19967** | **0.13957** | **0.07523** | **0.05520** | **0.21635** |

Bold cells exceed the limit. The status file counts regimes failing at least two axes on the original suite. The full per-check JSON and cgroup measurements are in repair/. The scripts replay.sh, controls.sh and harbor.sh reproduce the main suites, control runs and native Harbor jobs respectively.

## Native Harbor 0.28.0 and handoff

Harbor nop scored 0.0 with 2/4 checks in 0.906 s and no Harbor exceptions.

Harbor oracle scored 1.0 with 89/89 checks in 52.917 s and no Harbor exceptions.

The public tree has eight files. PUBLIC-HANDOFF.md lists their SHA-256 hashes. No hosted frontier-agent trial was run. Control results establish discrimination against the measured implementations only.
