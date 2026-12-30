# Role A repair of the rolling donor panel

The repaired task is `bme-144-bioinformati-souporcell3-robust-de`, T05_CSB, compbio-gpu, on ARM64 CPU. The current Role B report covers the four-lane task. The earlier Role C report describes the archived two-capture design. Its 22 checks are excluded here.

## Defect and repair

The prior oracle treated the first inherited block as a mixture of readout cell states. Role B observed mean singlet RMS of 0.21606 for Expression and 0.27955 for Compound, giving 84/86 checks and zero reward. A fresh worker has no lane index. The reference now compares two possible origins jointly across all donors and shared loci. It sums out the three diploid states at each donor and locus under a population prior. Discovery uses the supplied heterozygote expression and discovery ambient fraction. A later transfer uses the mean of the opposing expression states and the readout background. Both use sequencing error and the same effective-count tempering. This is approximate model selection because the inherited statistics include fractional reliability weights and related donors. A tie selects readout. A locus without counts keeps its genotype prior, as does the entire new block.

The anchor-only change passed all 86 checks on both initial runs. Its minimum margin on the independent seed 330170923 was 13.49% on Skew escape. That seed became a regression and calibration case. The final model also uses major-donor posterior mass from unequal mixtures when fitting the current lane. It approximates the unknown minor contribution during that fit by the background-adjusted population mean. Scoring integrates both contributors' genotypes and states for retained candidates, removes the leading donor's own droplet contribution and sums orientations. A global calibration discounts final pair odds with increasing mean absolute allelic bias. No per-group constants or lane identifiers enter the reference. Only singlet-weighted outgoing counts cross the call boundary.

The final reference passed the original thresholds before any calibration of ceilings. The stronger within-lane fit left more than 28% slack throughout the dosage column. We kept the original five metrics, discovery floors, seed, cases, weights, formulas and verification logic. We lowered ceilings with surplus margin in both the public table and the internal CAPS constant. No ceiling increased. The previous table and original generator are retained under `repair-results/pilot/`. The comparison in `repair-results/calibration/limits.log` uses the official suite and seed 330170923 only. The additional holdout was reserved for verification.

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

Build the environment as `bmebench-a-bme-144-bioinformati-souporcell3-robust-de:dev`. Run `./run-repair oracle dev` and `./run-repair oracle holdout`, then repeat with the suffix `-repeat` on each output name. For each control use its name as both arguments. The Docker runs use automatic removal, no network, two CPUs and a 3 GiB memory limit. Holdout overrides only BASE_SEED in a private read-only mount. All runs install the candidate, run smoke and execute the same test shell. The task manifest, source digests, raw per-lane results, build and regression logs are in `repair-results/`. The public inventory is in `PUBLIC-HANDOFF.md`. Run `python3 certify-repair.py` to verify the receipts and regenerate the tables. Percentage margins use unrounded values and equal 100 times one minus the observed error divided by its ceiling. Discovery margins divide the excess over the floor by the achieved value.

## Final receipts

| Run | Reward | Checks | Failed groups of 6 | Seconds | Peak MiB | Dosage | Singlet | Escape | Doublet | Pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 86/86 | 0 | 99.691 | 436.75 | 0.134311 | 0.173891 | 0.374539 | 1.801157 | 0.422637 |
| dev-repeat | 1.0 | 86/86 | 0 | 106.913 | 444.21 | 0.134311 | 0.173891 | 0.374539 | 1.801157 | 0.422637 |
| holdout | 1.0 | 86/86 | 0 | 100.489 | 460.18 | 0.134655 | 0.177198 | 0.374537 | 1.797419 | 0.424648 |
| holdout-repeat | 1.0 | 86/86 | 0 | 121.243 | 438.49 | 0.134655 | 0.177198 | 0.374537 | 1.797419 | 0.424648 |
| holdout-b | 1.0 | 86/86 | 0 | 114.841 | 437.77 | 0.134854 | 0.177853 | 0.379178 | 1.829536 | 0.429450 |
| holdout-c | 1.0 | 86/86 | 0 | 108.081 | 458.07 | 0.134710 | 0.175882 | 0.375899 | 1.822346 | 0.429834 |
| nop | 0.0 | 40/86 | 6 | 35.548 | 409.09 | 0.382641 | 0.995425 | 0.093012 | 5.403178 | 0.994050 |
| standalone_bypass | 0.0 | 40/86 | 6 | 33.760 | 450.95 | 0.382641 | 0.995425 | 0.093012 | 5.403178 | 0.994050 |
| decoupled_or_static | 0.0 | 53/86 | 6 | 122.361 | 450.58 | 0.256756 | 0.237099 | 0.524133 | 3.230557 | 0.699154 |
| strong_competent_baseline | 0.0 | 72/86 | 6 | 128.230 | 438.10 | 0.139195 | 0.070078 | 0.631001 | 2.976672 | 0.438319 |
| r0_winner | 0.0 | 70/86 | 6 | 324.483 | 481.46 | 0.173992 | 0.436598 | 0.324896 | 3.872200 | 0.584200 |
| Harbor | 1.0 | 86/86 | 0 | 114.497 | 443.28 | 0.134311 | 0.173891 | 0.374539 | 1.801157 | 0.422637 |

Native Harbor 0.28.0 trial bme-144-bioinformati-souporcell3__qQXoxvu finished with no exception. The slowest oracle took 121.243 s, leaving 4.95× against the 600 s budget. Peak oracle RSS was 460.18 MiB. There are no GPU allocations. Every control completed 18 experiments and passed the integrity, probe and resource checks.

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
| Skew | 0.140611 (21.00%) | 0.176715 (21.46%) | 0.397636 (19.02%) | 1.967870 (21.91%) | 0.448921 (22.20%) |
| Sibships | 0.123592 (21.78%) | 0.180465 (19.07%) | 0.360639 (20.04%) | 1.703802 (21.48%) | 0.404980 (23.30%) |
| Coincidence | 0.135597 (20.24%) | 0.193472 (18.71%) | 0.386406 (21.14%) | 1.890286 (21.89%) | 0.448918 (21.65%) |
| Expression | 0.138625 (20.79%) | 0.138312 (23.58%) | 0.347579 (20.46%) | 1.593148 (20.74%) | 0.372844 (21.34%) |
| Background | 0.127909 (21.04%) | 0.169653 (21.46%) | 0.376238 (20.46%) | 1.684234 (20.93%) | 0.388726 (21.47%) |
| Compound | 0.139530 (20.72%) | 0.184732 (19.68%) | 0.378734 (19.42%) | 1.967601 (20.98%) | 0.471432 (20.90%) |
| Pooled | 0.134311 (20.99%) | 0.173891 (20.60%) | 0.374539 (19.80%) | 1.801157 (21.35%) | 0.422637 (21.73%) |

Minimum recall was 1.000000 against 0.80 (20.00%). Minimum ARI was 1.000000 against 0.83 (17.00%). All discovery and lane metrics matched exactly on repeat.

### Holdout seed 731905241

| Group | Dosage | Singlet | Escape | Doublet | Pair |
|---|---:|---:|---:|---:|---:|
| Skew | 0.142128 (20.15%) | 0.184651 (17.93%) | 0.401419 (18.24%) | 1.940111 (23.01%) | 0.444074 (23.04%) |
| Sibships | 0.125667 (20.46%) | 0.184580 (17.23%) | 0.366278 (18.79%) | 1.717298 (20.86%) | 0.411080 (22.14%) |
| Coincidence | 0.134528 (20.87%) | 0.197892 (16.85%) | 0.389699 (20.47%) | 1.909287 (21.10%) | 0.444043 (22.51%) |
| Expression | 0.139588 (20.24%) | 0.141444 (21.85%) | 0.353049 (19.21%) | 1.581750 (21.31%) | 0.373051 (21.30%) |
| Background | 0.127206 (21.48%) | 0.171648 (20.53%) | 0.366411 (22.53%) | 1.675257 (21.35%) | 0.395560 (20.09%) |
| Compound | 0.138814 (21.13%) | 0.182972 (20.45%) | 0.370368 (21.20%) | 1.960815 (21.25%) | 0.480081 (19.45%) |
| Pooled | 0.134655 (20.79%) | 0.177198 (19.09%) | 0.374537 (19.80%) | 1.797419 (21.51%) | 0.424648 (21.36%) |

Minimum recall was 1.000000 against 0.80 (20.00%). Minimum ARI was 1.000000 against 0.83 (17.00%). All discovery and lane metrics matched exactly on repeat.

### Singlet RMS by lane on the official suite

| Group | Lane 1 | Lane 2 | Lane 3 | Lane 4 |
|---|---:|---:|---:|---:|
| Skew | 0.165828 | 0.172334 | 0.179622 | 0.189078 |
| Sibships | 0.151233 | 0.184709 | 0.192173 | 0.193743 |
| Coincidence | 0.183254 | 0.199919 | 0.192087 | 0.198626 |
| Expression | 0.147644 | 0.132135 | 0.136654 | 0.136816 |
| Background | 0.168417 | 0.162717 | 0.172610 | 0.174868 |
| Compound | 0.178493 | 0.179540 | 0.189494 | 0.191401 |

### Independent stress checks

Two additional independent seeds test variation across cohorts. The summary below includes all three holdouts. Averages across seeds are diagnostic only. Each run still has its own 86 grading checks and receives its own reward.

| Seed | Checks | Lowest margin | Highest margin | Pooled minimum | Pooled maximum |
|---|---:|---:|---:|---:|---:|
| 731905241 | 86/86 | 16.852% | 23.037% | 19.088% | 21.510% |
| 248136579 | 86/86 | 14.090% | 25.014% | 18.789% | 20.674% |
| 640285713 | 86/86 | 16.535% | 22.360% | 19.508% | 20.759% |

Across the three independent cohorts, the 35 mean margins range from 17.074% to 22.199%.

