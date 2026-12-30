# Role A repair of the rolling donor panel

The repaired task is `bme-144-bioinformati-souporcell3-robust-de`, T05_CSB, compbio-gpu, on ARM64 CPU. The current Role B report covers the four-lane task. The earlier Role C report describes the archived two-capture design. Its 22 checks are excluded here.

## Defect and repair

The prior oracle treated the first inherited block as a mixture of readout cell states. Role B observed mean singlet RMS of 0.21606 for Expression and 0.27955 for Compound, giving 84/86 checks and zero reward. A fresh worker has no lane index. The reference now compares two possible origins jointly across all donors and shared loci. It sums out the three diploid states at each donor and locus under a population prior. Discovery uses the supplied heterozygote expression and discovery ambient fraction. A later transfer uses the mean of the opposing expression states and the readout background. Both use sequencing error and the same effective-count tempering. This is approximate model selection because the inherited statistics include fractional reliability weights and related donors. A tie selects readout. A locus without counts keeps its genotype prior, as does the entire new block.

The anchor-only change passed all 86 checks on both initial runs. Its minimum margin on the independent seed 330170923 was 13.49% on Skew escape. That seed became a regression and calibration case. The final model also uses major-donor posterior mass from unequal mixtures when fitting the current lane. It approximates the unknown minor contribution during that fit by the background-adjusted population mean. Scoring integrates both contributors' genotypes and states for retained candidates, removes the leading donor's own droplet contribution and sums orientations. The final pair odds account for mean absolute allelic bias. Since singlet and doublet errors are class-conditional, the implementation shrinks prior log odds toward those of the midpoint of the permitted prior range. It takes a damped Newton step on the common log odds toward the specified number of doublets. This approximates the effect of conditioning on class counts. No per-group constants or lane identifiers enter the reference. Only singlet-weighted outgoing counts cross the call boundary.

The major-donor update passed the original thresholds before any calibration of ceilings. The stronger within-lane fit left more than 28% slack throughout the dosage column. We kept the original five metrics, discovery floors, seed, cases, weights, formulas and verification logic. We lowered ceilings with surplus margin in both the public table and the internal CAPS constant. No ceiling increased. The previous table and original generator are retained under `repair-results/pilot/`. The comparison in `repair-results/calibration/limits.log` uses the official suite and seed 330170923 only. The only changes to scoring were the matching public and internal ceiling tables. The discovery and readout algorithms remain solely in the solution.

Three more seeds tested variation in class calibration. The pre-correction candidate passed 86/86 on each, but seed 248136579 had only 14.09% headroom on Expression doublet loss. Using the known doublet count lifted that to 14.98%. We reduced the discount for allelic bias from 0.5 to 0.4 times mean absolute bias to avoid suppressing genuine pairs. These three suites are now regression tests. The final unseen seed 574821603 was reserved until this change. No grading limit changed during this refinement. The earlier oracle artifacts are recorded under `repair-results/initial/` and the directories ending in `-eval`.

## System execution and boundaries

The prefetched eight-page text, commit 97fbf4de5d2308a8eae0adf3e976ab7d8c8e52b6, line-level extraction and license are documented in `PROVENANCE.md`. The task starts at sparse aligned REF/ALT counts. Discovery overclusters cell affinities, merges fragments using diploid evidence, repairs missing or mixed profiles, estimates singlet reliability and protects vulnerable donors. Cached candidate profiles and sparse membership products reduce repeated work. The compiled Rust operator performs annealed likelihood projection, count accumulation and locked center updates. The verifier compiles a second copy, tests binary parity and uses the resulting labels for the single permutation shared by all four lanes. Its sufficient statistics are the only link to the first readout. The reference caches joint likelihood kernels across posterior refinements.

The 18 separately parameterized assays use six scoring groups with three experiments each. They vary abundance, outbred relatives, correlated reads, opposing expression, ambient contamination and combinations thereof. The four commits use overlapping panels, independent droplets and fresh processes. A commit cannot recover previously discarded readout pairs. This is a synthetic computational benchmark. It makes no clinical accuracy claim.

The contract fixes the coordinate and strand conventions, missing depth, half-panel offset, order of commits, rounding, tie behavior, pair columns, matching, transfer weights, numerical tolerances and budgets. No time interpolation or padding is needed. The tiny public smoke checks interfaces only. Private tests in `anchor-test.py` cover both sources at polarized and balanced expression, fractional counts, individual zeros and empty overlaps. `repair-assay.py` checks all 35 caps, 18 captures and 72 transfers, calibration continuity, mass conservation and perfect-score indexing with shuffled donor order.

## Controls

* `nop` leaves the uninformative starter in place.
* `standalone_bypass` runs a separate four-pass projection and four-lane analysis outside the graded hooks. Its output cannot change the projection that the grader consumes.
* `decoupled_or_static` uses repaired inherited counts and state-aware readout likelihoods with no within-lane refit.
* `strong_competent_baseline` uses the complete discovery method, repaired inherited evidence, burst likelihoods, both states, both orientations, diploid marginalization and repeated joint fitting. It scores against the fitted genotypes including the droplet's own observations. This favors singlets even when a second donor contributed.
* `r0_winner` replays the archived winning modules unchanged. The earlier replay evidence is in `r0/`. It still accepts the rolling interface.

## Reproduction

Build the environment as `bmebench-a-bme-144-bioinformati-souporcell3-robust-de:dev`. Run `./run-repair oracle dev` and `./run-repair oracle holdout-d`, then repeat with the suffix `-repeat` on each output name. Use `holdout`, `holdout-b` and `holdout-c` for the three additional stress runs. For each control use its name as both arguments. Run native Harbor with `harbor run -c repair-results/harbor.yaml` from this directory using an empty job destination. The Docker runs use automatic removal, no network, two CPUs and a 3 GiB memory limit. Holdout overrides only BASE_SEED in a private read-only mount. The direct runs install the candidate and run smoke. Both runners execute the same test shell. The task manifest, source digests, raw per-lane results, build and regression logs are in `repair-results/`. The public inventory is in `PUBLIC-HANDOFF.md`. Run `python3 certify-repair.py` to verify the receipts and regenerate the tables. Percentage margins use unrounded values and equal 100 times one minus the observed error divided by its ceiling. Discovery margins divide the excess over the floor by the achieved value.

The host was heavily shared. To check sensitivity to CPU scheduling, `./run-repair oracle timing` and the final replay of seed 731905241 restrict scheduling to the host's faster CPU set while retaining the two-CPU quota. The timing-two run uses the two cores described below. All other Docker runs and Harbor use default affinity. When the private runner was edited in place, three already-running shell instances reported a trailing shell error after the containers had completed. It affected the host exit status for dev-repeat, holdout-d-repeat and holdout-c. The logs contain complete Docker results. The subsequent run for seed 731905241 was launched separately. The private runner has since been corrected. The certification script checks result counts, rewards, inputs, integrity, resources and repeat equality independently of launcher output.

A native run under shared load took 157.509 seconds. Harbor now allows 720 seconds, exceeding four times that measurement. The internal 600-second cutoff, per-call limits and reward function stayed fixed. The before and after manifests differ only in task.toml. The final Harbor trial checks the changed metadata. The extra `timing-two` run restricts scheduling to CPUs 5 and 16 with the same two-CPU quota. Docker records both CPU time and elapsed time in the timing logs.

## Final receipts

| Run | Reward | Checks | Failed groups of 6 | Seconds | Peak MiB | Dosage | Singlet | Escape | Doublet | Pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 86/86 | 0 | 137.774 | 442.21 | 0.134315 | 0.174417 | 0.373477 | 1.798487 | 0.422645 |
| dev-repeat | 1.0 | 86/86 | 0 | 138.606 | 456.82 | 0.134315 | 0.174417 | 0.373477 | 1.798487 | 0.422645 |
| holdout-d | 1.0 | 86/86 | 0 | 146.350 | 434.43 | 0.134812 | 0.177409 | 0.379246 | 1.826797 | 0.428928 |
| holdout-d-repeat | 1.0 | 86/86 | 0 | 142.880 | 456.86 | 0.134812 | 0.177409 | 0.379246 | 1.826797 | 0.428928 |
| holdout | 1.0 | 86/86 | 0 | 138.319 | 435.97 | 0.134656 | 0.177083 | 0.374260 | 1.796570 | 0.424539 |
| holdout-b | 1.0 | 86/86 | 0 | 134.160 | 458.86 | 0.134855 | 0.178045 | 0.378357 | 1.827111 | 0.429545 |
| holdout-c | 1.0 | 86/86 | 0 | 143.051 | 434.78 | 0.134712 | 0.176227 | 0.375045 | 1.819994 | 0.429897 |
| nop | 0.0 | 40/86 | 6 | 35.548 | 409.09 | 0.382641 | 0.995425 | 0.093012 | 5.403178 | 0.994050 |
| standalone_bypass | 0.0 | 40/86 | 6 | 33.760 | 450.95 | 0.382641 | 0.995425 | 0.093012 | 5.403178 | 0.994050 |
| decoupled_or_static | 0.0 | 53/86 | 6 | 122.361 | 450.58 | 0.256756 | 0.237099 | 0.524133 | 3.230557 | 0.699154 |
| strong_competent_baseline | 0.0 | 72/86 | 6 | 128.230 | 438.10 | 0.139195 | 0.070078 | 0.631001 | 2.976672 | 0.438319 |
| r0_winner | 0.0 | 70/86 | 6 | 324.483 | 481.46 | 0.173992 | 0.436598 | 0.324896 | 3.872200 | 0.584200 |
| Harbor | 1.0 | 86/86 | 0 | 130.385 | 459.98 | 0.134315 | 0.174417 | 0.373477 | 1.798487 | 0.422645 |
| timing | 1.0 | 86/86 | 0 | 144.493 | 441.00 | 0.134315 | 0.174417 | 0.373477 | 1.798487 | 0.422645 |
| timing-two | 1.0 | 86/86 | 0 | 96.916 | 455.69 | 0.134315 | 0.174417 | 0.373477 | 1.798487 | 0.422645 |
| Harbor before timeout change | 1.0 | 86/86 | 0 | 157.509 | 437.63 | 0.134315 | 0.174417 | 0.373477 | 1.798487 | 0.422645 |

Native Harbor 0.28.0 trial bme-144-bioinformati-souporcell3__vygNzuj finished with no exception. The slowest oracle took 157.509 s, leaving 4.57× against the 720 s Harbor timeout and 3.81× against the unchanged 600 s internal safety cutoff. Peak oracle RSS was 459.98 MiB. There are no GPU allocations. Every control completed 18 experiments and passed the integrity, probe and resource checks.

### Discovery and run validity

| Run | Minimum recall | Minimum ARI | Passed integrity, probe and resource checks |
|---|---:|---:|---:|
| dev | 1.000000 | 1.000000 | 15/15 |
| dev-repeat | 1.000000 | 1.000000 | 15/15 |
| holdout-d | 1.000000 | 1.000000 | 15/15 |
| holdout-d-repeat | 1.000000 | 1.000000 | 15/15 |
| holdout | 1.000000 | 1.000000 | 15/15 |
| holdout-b | 0.987179 | 0.998842 | 15/15 |
| holdout-c | 1.000000 | 1.000000 | 15/15 |
| nop | 0.000000 | 0.000000 | 15/15 |
| standalone_bypass | 0.000000 | 0.000000 | 15/15 |
| decoupled_or_static | 1.000000 | 1.000000 | 15/15 |
| strong_competent_baseline | 1.000000 | 1.000000 | 15/15 |
| r0_winner | 1.000000 | 1.000000 | 15/15 |
| Harbor | 1.000000 | 1.000000 | 15/15 |
| timing | 1.000000 | 1.000000 | 15/15 |
| timing-two | 1.000000 | 1.000000 | 15/15 |
| Harbor before timeout change | 1.000000 | 1.000000 | 15/15 |

### Strong baseline errors on the two failed axes

| Group | Escape | Ceiling | Doublet | Ceiling |
|---|---:|---:|---:|---:|
| Skew | 0.710658 | 0.491 | 3.511054 | 2.52 |
| Sibships | 0.623146 | 0.451 | 2.883532 | 2.17 |
| Coincidence | 0.671647 | 0.490 | 3.235361 | 2.42 |
| Expression | 0.555065 | 0.437 | 2.461606 | 2.01 |
| Background | 0.624104 | 0.473 | 2.768794 | 2.13 |
| Compound | 0.601384 | 0.470 | 2.999684 | 2.49 |
| Pooled | 0.631001 | 0.467 | 2.976672 | 2.29 |

### Official seed 918273645

| Group | Dosage | Singlet | Escape | Doublet | Pair |
|---|---:|---:|---:|---:|---:|
| Skew | 0.140643 (20.99%) | 0.180742 (19.67%) | 0.392022 (20.16%) | 1.953912 (22.46%) | 0.449610 (22.08%) |
| Sibships | 0.123590 (21.78%) | 0.179246 (19.62%) | 0.362110 (19.71%) | 1.707043 (21.33%) | 0.404980 (23.30%) |
| Coincidence | 0.135565 (20.26%) | 0.188736 (20.70%) | 0.392241 (19.95%) | 1.902935 (21.37%) | 0.448301 (21.76%) |
| Expression | 0.138659 (20.77%) | 0.144500 (20.17%) | 0.338578 (22.52%) | 1.573241 (21.73%) | 0.373185 (21.27%) |
| Background | 0.127927 (21.03%) | 0.172313 (20.23%) | 0.372581 (21.23%) | 1.675420 (21.34%) | 0.388364 (21.54%) |
| Compound | 0.139505 (20.74%) | 0.180963 (21.32%) | 0.383328 (18.44%) | 1.978369 (20.55%) | 0.471432 (20.90%) |
| Pooled | 0.134315 (20.99%) | 0.174417 (20.36%) | 0.373477 (20.03%) | 1.798487 (21.46%) | 0.422645 (21.73%) |

Minimum recall was 1.000000 against 0.80 (20.00%). Minimum ARI was 1.000000 against 0.83 (17.00%). All discovery and lane metrics matched exactly on repeat.

### Fresh holdout seed 574821603

| Group | Dosage | Singlet | Escape | Doublet | Pair |
|---|---:|---:|---:|---:|---:|
| Skew | 0.141425 (20.55%) | 0.183380 (18.50%) | 0.393360 (19.89%) | 1.952223 (22.53%) | 0.459124 (20.43%) |
| Sibships | 0.126558 (19.90%) | 0.185395 (16.86%) | 0.374192 (17.03%) | 1.790141 (17.51%) | 0.428168 (18.91%) |
| Coincidence | 0.133652 (21.38%) | 0.189847 (20.23%) | 0.393152 (19.76%) | 1.906274 (21.23%) | 0.447162 (21.96%) |
| Expression | 0.139189 (20.46%) | 0.149797 (17.24%) | 0.353084 (19.20%) | 1.623912 (19.21%) | 0.383300 (19.14%) |
| Background | 0.126923 (21.65%) | 0.175735 (18.64%) | 0.370288 (21.72%) | 1.670353 (21.58%) | 0.388275 (21.56%) |
| Compound | 0.141125 (19.82%) | 0.180299 (21.61%) | 0.391399 (16.72%) | 2.017878 (18.96%) | 0.467538 (21.55%) |
| Pooled | 0.134812 (20.70%) | 0.177409 (18.99%) | 0.379246 (18.79%) | 1.826797 (20.23%) | 0.428928 (20.57%) |

Minimum recall was 1.000000 against 0.80 (20.00%). Minimum ARI was 1.000000 against 0.83 (17.00%). All discovery and lane metrics matched exactly on repeat.

### Singlet RMS by lane on the official suite

| Group | Lane 1 | Lane 2 | Lane 3 | Lane 4 |
|---|---:|---:|---:|---:|
| Skew | 0.171858 | 0.179145 | 0.180745 | 0.191222 |
| Sibships | 0.154555 | 0.183971 | 0.189611 | 0.188848 |
| Coincidence | 0.180214 | 0.194540 | 0.187857 | 0.192334 |
| Expression | 0.152704 | 0.139246 | 0.143739 | 0.142311 |
| Background | 0.172586 | 0.164991 | 0.174385 | 0.177288 |
| Compound | 0.176421 | 0.174285 | 0.186597 | 0.186550 |

### Independent stress checks

The first three seeds became regression cases during probability calibration. The fourth seed was held out until that calibration was frozen. Every run has its own 86 checks and its own reward. Means across seeds are diagnostic only.

| Seed | Checks | Lowest margin | Highest margin | Pooled minimum | Pooled maximum |
|---|---:|---:|---:|---:|---:|
| 731905241 | 86/86 | 16.635% | 23.411% | 19.140% | 21.547% |
| 248136579 | 86/86 | 15.006% | 24.699% | 18.701% | 20.673% |
| 640285713 | 86/86 | 18.057% | 22.193% | 19.531% | 20.758% |
| 574821603 | 86/86 | 16.724% | 22.531% | 18.791% | 20.699% |

Across all four stress cohorts, the 35 mean margins range from 17.766% to 22.082%.

The official run clears the 18–24% target on every cell. The unseen cohort clears that target on pooled metrics. Individual stress cells can fall outside that narrower band. The table reports their full ranges.

