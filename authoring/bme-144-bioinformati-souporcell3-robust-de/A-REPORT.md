# Role A verification of the split-library donor panel, Round 2

Task `bme-144-bioinformati-souporcell3-robust-de` uses T05_CSB and the compbio-gpu ARM64 base. This is a CPU task. The previous Role B report was reviewed in full. The archived Round 1 task is unchanged. Historical reports and controls remain private.

**Margin exception for Role B.** The development and validation suites met the requested 15–24% band on all 25 cells. On the additional seed drawn after the final freeze, four cells missed that authoring target. Skew singlet had 26.47%, Sibships singlet 27.21%, Coincidence escape 13.75% and Compound escape 12.04%. All four still passed the public caps. No final run exceeded 28% slack. The independent figures are included separately. I kept that additional seed out of calibration. A uniform 15–24% margin across all sampled seeds has not been established.

## Recovery and discrimination

The archived trial ended in `__hEmyg2C`. Its artifacts did not contain the two submitted files. The private `recover-r1.py` extracts the actual module writes and edits from steps 10, 11, 32, 34, 45, 53, 61, 63, 73, 77, 81, 87, 92, 96 and 101 of its trajectory. Step 85 edited only a temporary comparison variant. The extracted commands are in `r1-archive/replay.sh`. The resulting files in `a-controls/r1_winner` run with the original signatures. Only the two-file install script is supplied separately. The original-suite Docker replay uses the archived bridge, smoke and tests. `prove-original.py` compares all scores against the recorded Harbor result after dropping wall times. The output and hashes are in `r2-results/replay.log`.

The winner marginalizes donor pairs, expression states and orientations within a row, updates diploid posteriors with evidence excluding the current observation and uses inferred family relationships. It assumes a new droplet per row. In a split capture each barcode group has exactly five physical events. Library 2 has the same events in a different order with opposite donor dominance. The single-row posterior discards information about which other row supports the same event. This affects the first lane and the singlet evidence passed into subsequent lanes.

## System and reference

The pinned source and its line-level extraction are documented in `PROVENANCE.md`. The public compiled Rust operator still performs annealed binomial assignment, weighted allele accumulation and locked updates. Its final labels fix the one permitted donor permutation. The ground truth never enters the two submitted functions. The split libraries and adaptive enrichment are synthetic extensions of the aligned-count task. These measurements do not establish clinical performance.

Each fresh readout process observes a single batch. The generator waits for validated outputs before sampling the next capture. Only the outgoing block is eligible. Dosage dispersion determines which two thirds of targets survive, and only burst-adjusted singlet mass carries evidence to them. The next raw measurements omit every discarded locus. Within each lane, the read counts for the two observations of each physical droplet are sampled separately. The cell states and donor identities persist across those observations.

The reference preserves the repaired discovery and overlap-source inference. It updates genotype marginals over sparse read categories and subtracts the current row's leading donor evidence in predictive scoring. Partner genotype uncertainty is integrated for plausible major states. It retains ordered donor and state likelihoods until it has combined the libraries. The partner axes reverse in the second view. Each candidate barcode edge integrates the common event once under its prior. All 120 permutations contribute to row marginals. A second pass uses the resulting major-donor weights to refresh genotypes. The reference then adjusts doublet odds using the known droplet count. The slope of expected count with respect to log odds is the sum of within-matching count variance and variance of the conditional mean across matchings. It uses a bounded damped update because the genotype likelihoods are approximate. This inference is approximate because it screens major candidates, uses factorized genotype beliefs and approximates minor contributions during adaptation. It has no seed, regime or future-panel input.

Each of four regimes has six experiments. Skew includes shifted ambient composition, Sibships includes strong expression bias, Coincidence includes high ambient burden, and Compound couples relatedness, skew, expression bias and repeated reads. The candidate has no regime labels. There are 96 scored lane calls plus 24 discovery calls. Each replicate uses a fresh container. Resources include engine compilation, probes, generation, isolated calls, transfers and scoring. The first pilot had a very low pair miss rate. Reducing read coverage made the complementary information consequential across successive captures. The final suite uses a common root scale for the lane losses, including the square root of mean doublet log loss and the RMS binary pair error. The verifier averages these lane errors, first within experiments and then across experiments, before applying the limits. The 960-second inner budget accommodates the larger suite and fresh interpreter startup. The outer timeout is 1080 seconds.

## Private checks

- `strong_competent_baseline` uses the same discovery, origin-aware anchor, two-state read likelihood, donor uncertainty, self-evidence correction and major-donor update. It matches full event distributions by Hungarian assignment with a prior correction, then blends matched and individual posteriors. It collapses states and orientations before matching and chooses one permutation.
- `decoupled_or_static` runs the archived Round 1 reference, including full within-row posterior refinement. It treats the two libraries independently.
- `standalone_bypass` executes a separate four-lane pipeline with its own projection and the new readout code outside the required hooks. Its outputs never reach the graded calls. Its graded scores therefore equal the untouched starter. `nop` runs the starter without installing any changes.
- `independent_refit` additionally exercises a standalone approach through both graded hooks. It fits each lane independently, uses the split-library classifier and aligns its locally estimated donor dosages to the incoming overlap by linear assignment.
- `test-assay-r2` checks the public limits against the generator, both hashes, depth and barcode invariants, selection ties, missing targets, effective count identities, loss of pair evidence, conservation and zero-error predictions under permuted donor indexing.

The exact inputs to each Docker run, logs, results, code digests and reward files are under `r2-results/<name>`. Use `freeze-r2` to audit and build, `run-r2 <mode> <new-directory> [base-seed]` to reproduce a run and `certify-r2.py` to check the scored artifacts. The calibration directories are pilots under provisional limits. The scored matrix below uses the final ceilings. `PUBLIC-HANDOFF.md` covers every agent-visible source and the private frozen manifest covers the entire task. No controls, suite seeds or provenance identifiers are in the build context. Role B should perform independent Harbor verification.

The private intervention test in `interventions.py` uses opposite homozygotes to check complementary shares, follows barcode identities through both permutations and rejects an attempted lane skip. With identical seed and lane 1 reads, a dosage-only intervention changed the active status of 352–364 loci among the four tested panels. A separate event-only intervention left those targets fixed and changed 5,392–6,143 inherited ALT entries. See `r2-results/interventions.log`.

## Calibration record

The first two development runs used 126390481 and 78431469. Under the initial ceilings, seed 970183259 passed 88/88, but its Compound singlet margin was only 13.32%. That seed was promoted to calibration. The initial joint calibration used the three development results in `calibration`, `calibration-b` and `calibration-c`. The initial caps were the corresponding arithmetic means divided by 0.805, rounded to four decimal places. The clipping bounds in `calibrate-r2.py` did not bind. The earliest two result files retain the provisional ceilings used before calibration. No change was made to the observation model, scoring functions or reference based on the third result. A separate validation seed was generated after the revised build. The headroom requirement is an authoring check. A submission is graded solely against the stated limits.


The next test, seed 691300745, passed all 88 checks but margins varied between 0.17% and 29.86%. In particular, rare errors propagated across the Compound lanes. That seed became an explicit stress regression. The first adjustment using row-wise variance improved one class at the expense of the other. A correction using the final row marginals with seed 692653502 also missed the authoring band. The final algorithm uses the variance across full matchings as described above. Seed 166023479 was drawn after this algorithm was fixed. It gave 88/88. The maximum margins were 24.17% on development and 24.16% on this fresh validation.

After reviewing both results I applied a development-only rule to tighten ceilings. For any axis exceeding 23% margin on development, `tighten.py` uses the development error divided by 0.77 and rounded down to four places. This reduced Skew pair from 0.5083 to 0.5051, Sibships singlet from 0.3103 to 0.3082 and Compound singlet from 0.2556 to 0.2517. The other 22 limits are unchanged. No solver code changed after 166023479 was drawn. The tightened Docker build was rerun from scratch on the two suites and controls. The validation scores were known at that point, so a further independent seed, 875062847, was drawn only after freezing the entire task.

The separate stress regression `match-stress` used exactly the final solver with provisional caps. Evaluating its recorded values against the tightened caps gives 88/88 with 7.82% to 26.83% margin. This demonstrates sensitivity of the per-regime margins to sampling variation, particularly in later lanes. Do not infer a uniform margin guarantee over arbitrary seeds. Retained pilot outputs under `r2-results` document these iterations. The directory `interrupted-prebuild` records a stopped staging run that had started with the old image before the first seed file existed. It contributes no scores.

## Reproducibility and cleanup

All manual verification runs used the requested ARM64 tag, disposable containers, two CPUs, the four requested thread environment variables set to two, a 4 GiB limit for scored runs and no network. The verifier restricts individual workers to one BLAS and OpenMP thread. Build identity is in `r2-results/image.txt`. The image tag was removed and the task-specific container list was empty after the last run. See `r2-results/cleanup.log` and `r2-results/manifest-check.log`. The status records readiness for independent review and separately flags the outstanding margin exception. The private certification script writes the score matrix and exits 2 when any authoring margin is outside the requested band. This exit is independent of the public verifier reward.

## Full Docker runs

| Run | Checks | Reward | Seconds | MiB | dosage | singlet | escape | doublet | pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 88/88 | 1.0 | 161.818 | 440.73 | 0.20592 | 0.17781 | 0.17987 | 0.91023 | 0.44789 |
| dev-repeat | 88/88 | 1.0 | 178.649 | 442.99 | 0.20592 | 0.17781 | 0.17987 | 0.91023 | 0.44789 |
| validation | 88/88 | 1.0 | 159.582 | 444.29 | 0.20610 | 0.18083 | 0.17647 | 0.89686 | 0.44621 |
| validation-repeat | 88/88 | 1.0 | 183.509 | 442.01 | 0.20610 | 0.18083 | 0.17647 | 0.89686 | 0.44621 |
| independent | 88/88 | 1.0 | 155.133 | 433.62 | 0.20555 | 0.17859 | 0.18190 | 0.90757 | 0.45376 |
| independent-repeat | 88/88 | 1.0 | 205.563 | 439.34 | 0.20555 | 0.17859 | 0.18190 | 0.90757 | 0.45376 |
| r1_winner | 68/88 | 0.0 | 675.274 | 586.92 | 0.20183 | 0.31361 | 0.53807 | 1.87595 | 0.85848 |
| strong_competent_baseline | 77/88 | 0.0 | 210.097 | 446.35 | 0.20846 | 0.23248 | 0.22516 | 1.22090 | 0.52334 |
| decoupled_or_static | 68/88 | 0.0 | 196.819 | 442.25 | 0.20751 | 0.29726 | 0.55900 | 1.89183 | 0.86231 |
| standalone_bypass | 44/88 | 0.0 | 44.767 | 431.26 | 0.38277 | 0.99536 | 0.09371 | 2.32080 | 0.99699 |
| nop | 44/88 | 0.0 | 56.665 | 418.9 | 0.38277 | 0.99536 | 0.09371 | 2.32080 | 0.99699 |
| independent_refit | 63/88 | 0.0 | 242.952 | 445.26 | 0.32428 | 0.81476 | 0.28386 | 3.15191 | 0.93967 |

All scored control runs completed 24 experiments and passed integrity, validity, determinism and resource checks. The longest oracle run took 205.563 s, giving 4.67× under the inner budget and 5.25× under the outer timeout. The largest combined oracle peak was 444.29 MiB. Repeats reproduced all metrics exactly, including every individual lane and discovery score.

Development uses 126390481 and validation uses 166023479. Independent replication uses 875062847. The held-out suites change only the base seed. Each cell below reports the ceiling, observed value and relative margin 100 × (1 − error / ceiling). All 25 limits bind jointly. The oracle also passed every discovery recall and ARI floor. The table uses the verifier's published units.

| Group | Axis | Ceiling | Dev | Margin | Validation | Margin | Independent | Margin | Winner | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Skew | dosage | 0.2529 | 0.203405 | 19.57% | 0.203888 | 19.38% | 0.202806 | 19.81% | 0.203492 | 0.204738 |
| Skew | singlet | 0.1736 | 0.136824 | 21.18% | 0.134615 | 22.46% | 0.127653 | 26.47% | 0.286698 | 0.187430 |
| Skew | escape | 0.2219 | 0.180332 | 18.73% | 0.180447 | 18.68% | 0.171815 | 22.57% | 0.545995 | 0.216217 |
| Skew | doublet | 1.0245 | 0.797096 | 22.20% | 0.821385 | 19.83% | 0.785958 | 23.28% | 1.854365 | 1.094091 |
| Skew | pair | 0.5051 | 0.388968 | 22.99% | 0.408208 | 19.18% | 0.397561 | 21.29% | 0.845740 | 0.454283 |
| Sibships | dosage | 0.2564 | 0.205930 | 19.68% | 0.204916 | 20.08% | 0.205149 | 19.99% | 0.195089 | 0.210133 |
| Sibships | singlet | 0.3082 | 0.237323 | 23.00% | 0.235324 | 23.65% | 0.224327 | 27.21% | 0.338973 | 0.294834 |
| Sibships | escape | 0.2155 | 0.173394 | 19.54% | 0.164997 | 23.44% | 0.180086 | 16.43% | 0.542469 | 0.241158 |
| Sibships | doublet | 1.2688 | 1.036450 | 18.31% | 0.975372 | 23.13% | 1.017499 | 19.81% | 1.907298 | 1.380673 |
| Sibships | pair | 0.6278 | 0.517304 | 17.60% | 0.483360 | 23.01% | 0.504069 | 19.71% | 0.863130 | 0.595834 |
| Coincidence | dosage | 0.2494 | 0.200880 | 19.45% | 0.200642 | 19.55% | 0.200718 | 19.52% | 0.201328 | 0.202807 |
| Coincidence | singlet | 0.1801 | 0.143274 | 20.45% | 0.141872 | 21.23% | 0.151576 | 15.84% | 0.300660 | 0.198563 |
| Coincidence | escape | 0.2265 | 0.192265 | 15.11% | 0.186578 | 17.63% | 0.195357 | 13.75% | 0.531845 | 0.220004 |
| Coincidence | doublet | 1.0097 | 0.837799 | 17.02% | 0.810277 | 19.75% | 0.837998 | 17.01% | 1.843647 | 1.121928 |
| Coincidence | pair | 0.4997 | 0.410136 | 17.92% | 0.400679 | 19.82% | 0.420510 | 15.85% | 0.851311 | 0.475160 |
| Compound | dosage | 0.2651 | 0.213477 | 19.47% | 0.214974 | 18.91% | 0.213523 | 19.46% | 0.207398 | 0.216151 |
| Compound | singlet | 0.2517 | 0.193813 | 23.00% | 0.211502 | 15.97% | 0.210790 | 16.25% | 0.328094 | 0.249107 |
| Compound | escape | 0.205 | 0.173480 | 15.38% | 0.173877 | 15.18% | 0.180327 | 12.04% | 0.531972 | 0.223277 |
| Compound | doublet | 1.176 | 0.969592 | 17.55% | 0.980386 | 16.63% | 0.988842 | 15.91% | 1.898477 | 1.286924 |
| Compound | pair | 0.6026 | 0.475132 | 21.15% | 0.492600 | 18.25% | 0.492891 | 18.21% | 0.873728 | 0.568084 |
| Pooled | dosage | 0.256 | 0.205923 | 19.56% | 0.206105 | 19.49% | 0.205549 | 19.71% | 0.201827 | 0.208457 |
| Pooled | singlet | 0.2299 | 0.177808 | 22.66% | 0.180828 | 21.34% | 0.178587 | 22.32% | 0.313606 | 0.232483 |
| Pooled | escape | 0.2172 | 0.179868 | 17.19% | 0.176475 | 18.75% | 0.181896 | 16.25% | 0.538071 | 0.225164 |
| Pooled | doublet | 1.1197 | 0.910234 | 18.71% | 0.896855 | 19.90% | 0.907574 | 18.94% | 1.875947 | 1.220904 |
| Pooled | pair | 0.5596 | 0.447885 | 19.96% | 0.446212 | 20.26% | 0.453758 | 18.91% | 0.858477 | 0.523340 |

## Failed ceiling cells by control

| Run | Skew | Sibships | Coincidence | Compound | Pooled |
|---|---|---|---|---|---|
| r1_winner | singlet, escape, doublet, pair | singlet, escape, doublet, pair | singlet, escape, doublet, pair | singlet, escape, doublet, pair | singlet, escape, doublet, pair |
| strong_competent_baseline | singlet, doublet | escape, doublet | singlet, doublet | escape, doublet | singlet, escape, doublet |
| decoupled_or_static | singlet, escape, doublet, pair | singlet, escape, doublet, pair | singlet, escape, doublet, pair | singlet, escape, doublet, pair | singlet, escape, doublet, pair |
| standalone_bypass | dosage, singlet, doublet, pair | dosage, singlet, doublet, pair | dosage, singlet, doublet, pair | dosage, singlet, doublet, pair | dosage, singlet, doublet, pair |
| nop | dosage, singlet, doublet, pair | dosage, singlet, doublet, pair | dosage, singlet, doublet, pair | dosage, singlet, doublet, pair | dosage, singlet, doublet, pair |
| independent_refit | dosage, singlet, escape, doublet, pair | dosage, singlet, escape, doublet, pair | dosage, singlet, escape, doublet, pair | dosage, singlet, escape, doublet, pair | dosage, singlet, escape, doublet, pair |

## Progression through the four commits

Mean over the 24 development experiments at each lane.

| Run | Lane | dosage | singlet | escape | doublet | pair |
|---|---:|---:|---:|---:|---:|---:|
| dev | 1 | 0.16442 | 0.10031 | 0.11581 | 0.56250 | 0.28142 |
| dev | 2 | 0.21803 | 0.18682 | 0.19956 | 0.98516 | 0.48760 |
| dev | 3 | 0.22066 | 0.21479 | 0.20349 | 1.04256 | 0.50996 |
| dev | 4 | 0.22058 | 0.20932 | 0.20061 | 1.05071 | 0.51256 |
| r1_winner | 1 | 0.16081 | 0.25102 | 0.50278 | 1.71936 | 0.81232 |
| r1_winner | 2 | 0.21428 | 0.32052 | 0.55143 | 1.91484 | 0.87225 |
| r1_winner | 3 | 0.21586 | 0.33767 | 0.55314 | 1.92739 | 0.87473 |
| r1_winner | 4 | 0.21635 | 0.34521 | 0.54493 | 1.94220 | 0.87460 |
| strong_competent_baseline | 1 | 0.16587 | 0.16929 | 0.15041 | 0.83856 | 0.34953 |
| strong_competent_baseline | 2 | 0.22104 | 0.23862 | 0.24391 | 1.30178 | 0.56402 |
| strong_competent_baseline | 3 | 0.22333 | 0.25287 | 0.25791 | 1.35608 | 0.58609 |
| strong_competent_baseline | 4 | 0.22358 | 0.26915 | 0.24843 | 1.38720 | 0.59373 |
