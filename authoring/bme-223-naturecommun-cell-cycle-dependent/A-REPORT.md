# Round 2 repair verification

**Ready for Role B.** The original independent verifier now passes 50/50. The expanded verifier passes 78/78 in native Harbor 0.28.0 and in two Docker runs on each of the development and held-out suites. The original and expanded suites have separate receipts.

## Failure and repair

The old program aborted on the supplied reciprocal translocation at call 524. The two possible library orders shared a dense table of 4,194,304 states, above its 4,000,000-entry rejection threshold. The exact input is in repair/relay524.in. The archived source reproduced the exception and signal 6 in Docker.

The repaired model shares path profiles and the inventory of exact probe matches. For each library order it intersects the supported histories across shared probes until stable. An order with no feasible joint assignment contributes zero mass. Each connected component contributes a log normalizer. Window log likelihoods use the same zero-signal reference in both orders, including when a window becomes constant after pruning. The oracle weights each conditional posterior by its evidence times the original order prior. It returns probabilities in the original, unpruned history order.

Before forming a window table or dense elimination workspace, the solver estimates storage. Over-budget branches enumerate the supported histories of a path, release the large tables, solve disjoint subproblems, and add their evidence. The fallback is exact. Runtime can still grow exponentially for arbitrary densely connected graphs outside the sampled layouts.

The Docker audit in repair/audit.log checks the old failure, the public smoke example, exhaustive enumeration on a two-pool genome and both execution modes on call 524. The 192 feasible joint assignments agree to 3.34e−16. Across all 12 rows of the counterexample the largest absolute difference from the independent solver was 3.11e−14 in the standard build and 3.01e−14 with the table budget reduced to 64 KiB to force splitting. The unchanged Role B verifier in r2-before-repair/tests ran in 33.322 seconds. All 35 losses match the archived independent results to seven decimal places, including the full 9,000-call relay panel and its repeat.

## Physical computation and limits

This task runs on two CPUs without a GPU on the authorized ARM64 image. The raw joins are local to main.cpp. The pinned C++ path engine constructs oriented alternating interval and junction walks before infer receives the genome. Short circles retain their closing edge. The verifier compares the driver and header byte for byte. The solver propagates reversed copies, fold capture and healing along the retained derivative, models single-unit circles and fused linear acentrics, and integrates homolog-specific base overlap in each measurement window. The marker counts tie those histories to reciprocal copies and a single shared order across the noisy early and late assays. PROVENANCE.md maps the paper and pinned implementation and identifies synthetic extensions.

## Calibration and independent validation

The six original panel generators retain their initial seeds and all original scored calls. Four additional regimes stress successive proximal ruptures, poorly resolved depth on aligned homologs, near-independent late phase on circular derivatives, and low late precision on mixed derivatives. Preliminary 9,000-call pilots showed greater seed variation on several panels. Four panels now have 18,000 calls and homolog cancellation has 27,000. Five panels retain 9,000 each. The ten panels have equal weight for the pooled limits. There are 144,000 scored calls, ten unscored boundary calls and a byte-identical relay repeat.

The independent implementation in b-controls/r2/ref_exact_genome.cpp provided two calibration runs at the final sample sizes. freeze.py uses the mean of their losses divided by 0.805, rounded to eight decimal places. Calibration receipts sizing and pilot2 use provisional limits and serve only as measurements. The new contract and grader have identical inclusive ceilings. The frozen file digests precede the single fresh seed drawn in repair/fresh.seed. Only the seed prefix differs on validation. The oracle agrees with the independent development losses within 1e−10 on all 55 cells.

Each entry is development / held-out headroom in percent, computed as 100 × (1 − loss / ceiling).

| Scope | Bridge | Linear | Circle | Phase pair | Dosage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | 19.46 / 19.61 | 19.34 / 19.44 | 19.26 / 19.22 | 19.38 / 19.82 | 19.35 / 20.04 |
| Inversions | 19.32 / 19.77 | 18.91 / 20.25 | 18.45 / 19.93 | 20.51 / 18.61 | 18.04 / 22.89 |
| Translocation relay | 19.58 / 19.10 | 18.22 / 20.42 | 20.75 / 20.12 | 18.69 / 22.22 | 19.04 / 19.17 |
| Homolog cancellation | 19.30 / 19.85 | 20.79 / 18.18 | 20.40 / 18.90 | 19.51 / 19.90 | 20.80 / 19.70 |
| Circles | 19.49 / 19.27 | 17.56 / 18.47 | 19.21 / 19.22 | 18.47 / 19.73 | 19.15 / 20.22 |
| Multiple chromosomes | 19.34 / 19.52 | 19.07 / 21.05 | 19.04 / 19.52 | 19.47 / 19.88 | 18.93 / 19.58 |
| Mixed | 19.69 / 19.50 | 19.02 / 19.54 | 17.96 / 18.06 | 19.71 / 18.18 | 18.61 / 19.07 |
| Proximal rupture | 19.72 / 19.74 | 18.11 / 18.55 | 18.73 / 18.14 | 18.57 / 21.37 | 19.29 / 17.51 |
| Weak depth | 19.31 / 19.85 | 21.75 / 19.30 | 19.36 / 18.76 | 20.56 / 18.22 | 19.57 / 19.67 |
| Phase instability | 19.44 / 20.10 | 19.41 / 18.15 | 19.28 / 20.26 | 18.30 / 19.65 | 19.52 / 20.04 |
| Noisy late | 19.61 / 19.23 | 19.23 / 20.16 | 19.17 / 19.06 | 19.69 / 20.68 | 19.67 / 21.07 |

| Docker run | Reward | Checks | Verifier seconds | Longest panel seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev1 | 1.0 | 78/78 | 53.104 | 7.037 | 424.7 |
| dev2 | 1.0 | 78/78 | 57.644 | 8.096 | 424.9 |
| fresh1 | 1.0 | 78/78 | 50.113 | 6.716 | 424.6 |
| fresh2 | 1.0 | 78/78 | 57.871 | 8.393 | 425.1 |

The 23 discrete checks cover output and conservation for every panel and the byte-identical repeat. All passed in each oracle run. Repeated runs have identical reported losses. The Docker runs used a 3 GiB container cap, 2 GiB candidate address space, two CPUs, four thread caps of two, automatic removal and no network. The minimum margin across per-panel and total verifier times was 10.37×. Native Harbor returned 1.0 for oracle and 0.0 for nop with no exceptions. The oracle verification phase took 56.625 seconds.

## Control results

All controls ran against the final grader. The five numeric columns are the pooled losses. A missing score means the starter emitted no rows.

| Control | Reward | Pass / 78 | Over / 55 | Bridge | Linear | Circle | Phase pair | Dosage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev1 | 1.0 | 78 | 0 | 0.43543946 | 0.08901906 | 0.25721473 | 0.17875914 | 0.00303966 |
| fresh1 | 1.0 | 78 | 0 | 0.43464770 | 0.08890307 | 0.25735270 | 0.17776273 | 0.00301359 |
| nop | 0.0 | 1 | — | — | — | — | — | — |
| standalone_bypass | 0.0 | 12 | 55 | 0.91121729 | 0.70618435 | 0.88925712 | 0.69200331 | 0.04351056 |
| decoupled_or_static | 0.0 | 12 | 55 | 0.94102711 | 0.64109713 | 0.96215975 | 0.69200331 | 0.03344248 |
| r1_winner | 0.0 | 12 | 55 | 0.80451149 | 0.44375501 | 0.69101751 | 0.43000829 | 0.02020241 |
| joint_map | 0.0 | 23 | 55 | 0.76984259 | 0.13562130 | 0.41148519 | 0.26098333 | 0.00461012 |
| strong_competent_baseline | 0.0 | 35 | 43 | 0.50470997 | 0.14956702 | 0.35169262 | 0.39276264 | 0.00682301 |
| map_order | 0.0 | 73 | 5 | 0.44824934 | 0.09899434 | 0.27161926 | 0.17928625 | 0.00349241 |

The standalone control expands class and site priors without following the arm. The decoupled control evolves each path with other paths held at baseline. The previous winning source is unchanged. The joint MAP control finds a single maximizing complete assignment by max-product with deterministic backtracking. The strong two-stage baseline computes the exact posterior for all noisy libraries, then conditions on every pool together using the path and order marginals from the first stage. This product approximation loses correlations. The order-only MAP control uses the full joint model but chooses the more probable order. All three MAP or two-stage controls passed format, conservation and repeatability.

The entries below identify exceeded ceilings. A dash indicates no exceeded ceiling.

| Scope | joint_map | strong_competent_baseline | map_order |
| --- | ---: | ---: | ---: |
| Pooled | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | — |
| Inversions | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | linear, dosage |
| Translocation relay | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | — |
| Homolog cancellation | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | linear, dosage |
| Circles | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | linear |
| Multiple chromosomes | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | — |
| Mixed | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | — |
| Proximal rupture | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | — |
| Weak depth | bridge, linear, circle, phase_pair, dosage | linear, phase_pair, dosage | — |
| Phase instability | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | — |
| Noisy late | bridge, linear, circle, phase_pair, dosage | linear, circle, phase_pair, dosage | — |

## Handoff

Run python3 verify.py here to check saved metrics, repeatability, controls, hashes and native receipts. The complete evidence is under repair/. The earlier runs/ directory predates this repair. The public manifest lists all ten public files. The filename and text scan covers the entire task directory. It found no source identity, host, personal account, shared path or mirror identifiers. The graph, driver and shape-only smoke example are unchanged. No symlinks or archives are present inside the task.
