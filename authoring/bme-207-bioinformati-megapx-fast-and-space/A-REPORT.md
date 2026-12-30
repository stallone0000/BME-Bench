# Role A engineering report

## Scope and source path

This CPU-only task extends the peptide assignment stage of the pinned C++ implementation. It begins with de novo calls and synthetic reference collections. It does not generate spectra, train a model, reproduce a patient cohort or evaluate diagnostic utility. See PROVENANCE.md for the exact paper and repository mapping. There were no prior B or C repair reports.

The fixed driver instantiates Mutate, loads the upstream score file unchanged, expands forward words for each reference, invokes HIBF::partition, serializes the actual panels, then invokes HIBF::multiIndexing. The starter preserves the original residue mapping, qMerizeSequence, symmetric table loading and presorting, recursive threshold search, delimiter handling, sort/unique and the insertion loop. A portable bit-sliced backend replaces network-fetched dependencies. The graded edits restore expansion and implement the shared layout and query pipeline. The unchanged public driver and header are digest checked. No executable left by an agent is ever selected.

The private coverage run on development batch 0 recorded 26,785 scored input windows after caching, 2,002,890 recursive calls, 10 filter builds and 2,708,950 calls at the insertion site. See final-logs/coverage.log. This is instrumented evidence for the reference. Functional replay constrains what submitted code computes, with no claim that arbitrary C++ implementations can be proven to follow a particular internal call graph.

## Design and discrimination

Each logical bin has an exact set of expanded words. The physical layout partitions that incidence relation into disjoint products of lists of words and labels. A lane can serve many accessions. This extension retains approximate membership, variable split sizing, per-peptide evidence and sample-level assignment while introducing a cost for dispatching collisions and updating fragmented collections. Fewer lanes save probes but can force excessive residual insertions. Long label lists make collisions expensive. Extra rows cost both aggregate storage and peak capacity.

The private implementation caches recursive score neighborhoods, estimates containment from sampled postings and groups related bins. Within a group it tabulates support masks and chooses reusable submasks by marginal reduction in insertion count. A subset dynamic program maintains minimum-cost disjoint tilings for the current dictionary. The panel allocator sorts by load and fanout, searches row densities and hash counts under the peak constraint and reprices excessive predicted collision traffic. It streams one filter at a time. Per-position bits prevent duplicate evidence during scatter. Candidate verification restores exact calls before global totals.

The verifier independently enumerates allowed keys from the least significant residue upward using a per-position loss budget. It compares sorted expanded incidence multisets, reconstructs the panels and membership masks, and tests every cell and both totals. The disjoint cover and absence of false negatives allow exact counting from true firing lanes. All costs derive from the reconstructed layout or observed collisions. Integer threshold comparisons replace the original premature floor. Exact rational comparisons enforce all 12 caps. Public smoke checks framing only. Private tests rejected early EOF, trailing bytes, invalid panel count, changed cell, wrong row total and wrong column total. See evidence/smoke.log.

## Workload and generalization

Each run uses 12 batches of 384 shuffled logical bins and 1600 queries, or 7,372,800 cells. The generator uses composition-weighted amino acid fragments, K/R termini, linked domain inclusion, substitutions, terminal truncation and variable private material. Peptides include internal and terminal fragments and unrelated backgrounds. The following batch descriptions index the exact parameters in tests/batches.py.

| ID | Main stress |
|---|---|
| 0 | Mixed domain inclusion and uncertain calls |
| 1 | Compartmentalized homology with short fragments |
| 2 | High score-loss allowance and sub-window proteins |
| 3 | Long domains and heterogeneous loads |
| 4 | Repeated low-complexity motifs and short queries |
| 5 | I/L call bias under wider score tolerance |
| 6 | High terminal attrition and irregular domain loss |
| 7 | Duplicate proteins and many short observations |
| 8 | Higher divergence across shared families and wider tolerance |
| 9 | Long domains with repeated peptide records |
| 10 | Skewed prevalence across families |
| 11 | Adjacent call exchanges and high background |

Development seed 312071 is shipped. Seed 791390209 provided an additional calibration check. Seed 490351727 was chosen after the final caps and implementation were frozen. Private reruns use the identical generator and grader with only the base seed changed. An earlier version with fixed pricing had only 11% reserve on one stress batch from a separate pilot seed. The revised pricing was tested again on that batch and reduced its false dispatch rate from 0.200665 to 0.174. The final limits balance worst-case writes against false dispatches.

The input envelope check and SHA-256 digests for all 36 batches are in check-data.py and final-logs/input-hashes.txt. The contract specifies digit order, original versus candidate direction, inclusive score and percentage cutoffs, valid starts, delimiter semantics, repetition, order, tie treatment, output packing, indexing, zero padding of unused lanes and exact cost denominators. All evidence is batch-local. There is no causal clock, implicit strand transformation or hidden rounding.

## Reproduction

Use ./launch build in this directory, then ./final-run dev1 dev2 fresh1 fresh2 blind1 blind2 and ./final-run nop standalone_bypass decoupled_or_static strong_competent_baseline. The launch script uses the prescribed tag, offline Docker, two CPUs, the four required thread settings, a 3 GiB limit and automatic removal. Tests run inside the same root container with an unprivileged solver subprocess. The task has no compose override or GPU request. This evidence comes from Docker verification. A blind model trial remains for the next role.

## Final numerical audit

Each entry shows the measured cost followed by the percent of the limit remaining, 100 × (limit − cost) / limit. The second lock uses the worst value of each axis over the entire suite. Exactly matching measurements, incidence totals and call totals were required between paired runs. Grading uses unrounded rational values.

| Lock | Metric | Limit | Development | Calibration check | Frozen blind |
|---|---|---:|---:|---:|---:|
| Mean | Storage | 2.89 | 2.364264 (18.19%) | 2.360474 (18.32%) | 2.343204 (18.92%) |
| Mean | Writes | 0.705 | 0.576236 (18.26%) | 0.578172 (17.99%) | 0.579791 (17.76%) |
| Mean | Reads | 3.8 | 3.125000 (17.76%) | 3.138889 (17.40%) | 3.152778 (17.03%) |
| Mean | False dispatches | 0.21 | 0.169927 (19.08%) | 0.169806 (19.14%) | 0.170392 (18.86%) |
| Mean | Peak panel | 3.95 | 3.249985 (17.72%) | 3.249983 (17.72%) | 3.249980 (17.72%) |
| Mean | Update fanout | 4.73 | 3.865451 (18.28%) | 3.870877 (18.16%) | 3.851997 (18.56%) |
| Worst | Storage | 3.075 | 2.557209 (16.84%) | 2.528196 (17.78%) | 2.540565 (17.38%) |
| Worst | Writes | 0.785 | 0.639027 (18.60%) | 0.653537 (16.75%) | 0.658261 (16.15%) |
| Worst | Reads | 3.9 | 3.166667 (18.80%) | 3.166667 (18.80%) | 3.166667 (18.80%) |
| Worst | False dispatches | 0.217 | 0.175914 (18.93%) | 0.178431 (17.77%) | 0.179784 (17.15%) |
| Worst | Peak panel | 4.0 | 3.249996 (18.75%) | 3.249997 (18.75%) | 3.249996 (18.75%) |
| Worst | Update fanout | 4.94 | 4.052083 (17.97%) | 4.067708 (17.66%) | 4.023438 (18.55%) |

| Suite | Run 1 seconds | Run 2 seconds | Max container MiB | Rewards |
|---|---:|---:|---:|---|
| dev | 36.08 | 47.97 | 289.51 | 1.0, 1.0 |
| fresh | 37.15 | 46.2 | 288.82 | 1.0, 1.0 |
| blind | 45.12 | 33.23 | 291.89 | 1.0, 1.0 |

The slowest verifier took 47.97 s, leaving a 12.5× factor to the 600 s limit. Timings include both verifier compilations, generation and replay. Container memory.peak includes the reference build. Hard discrete gates allow zero errors in every run. Invalid fields, excess incidence, missing or duplicate memberships, counts, calls, totals and trailing data all have zero tolerance.

## Negative controls

All four controls were executed in the final image. The first two fail at the cover check, before numerical scoring. The independent bypass implements a standalone inverse-neighborhood lookup and reports exact pairs. The verifier recompiles the public driver and ignores that executable. The static version expands correctly, orders bins by size and provisions each split by its largest member. The strong solver uses reciprocal containment, exact support groups, residual singletons, fanout-adjusted sorting, a row-density and hash-count search, and a seven-point sweep over the compression threshold. It selects the lowest predicted maximum normalized cost. Both numerical controls complete coverage, screening, confirmation and accounting correctly.

| Control | Reward | Batches failing a local cap | Pooled failures or first failed check |
|---|---:|---:|---|
| nop | 0.0 | n/a | incorrect reference cover |
| standalone_bypass | 0.0 | n/a | incorrect reference cover |
| decoupled_or_static | 0.0 | 12 |  bits writes peak |
| strong_competent_baseline | 0.0 | 12 |  bits writes false links |

The strong solver missed both false dispatch and update fanout ceilings together in batches 0, 1, 4, 6, 7 and 11. The following values are taken from final-logs/strong_competent_baseline.log. The full verifier logs also retain the static control's measurements.

| Batch | Storage | Writes | Reads | False | Peak | Links | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 2.8945759 | 0.7426923 | 3.0000000 | 0.2176232 | 3.0812671 | 5.2708333 | false, links |
| 1 | 2.9587815 | 0.7336379 | 3.0000000 | 0.2384679 | 2.8282959 | 5.5781250 | false, links |
| 2 | 2.8078547 | 0.6805966 | 2.8333333 | 0.2160513 | 3.2499844 | 5.0859375 | links |
| 3 | 2.7840909 | 0.6928086 | 2.6666667 | 0.2167307 | 3.2499956 | 4.9791667 | links |
| 4 | 2.9306126 | 0.6801368 | 2.8333333 | 0.2490881 | 2.9696301 | 5.3411458 | false, links |
| 5 | 2.8884309 | 0.7509652 | 3.0000000 | 0.2107566 | 3.2499825 | 5.2083333 | links |
| 6 | 2.9810698 | 0.7284546 | 3.1666667 | 0.2335622 | 2.8591323 | 6.0468750 | false, links |
| 7 | 2.9054597 | 0.7636897 | 3.0000000 | 0.2217694 | 2.9602766 | 5.2421875 | false, links |
| 8 | 2.8670292 | 0.7296213 | 2.6666667 | 0.2296565 | 3.2021358 | 4.9088542 | false |
| 9 | 2.9223100 | 0.7249124 | 3.1666667 | 0.2109915 | 3.2499661 | 5.4843750 | links |
| 10 | 2.9541497 | 0.7518439 | 2.6666667 | 0.2227230 | 3.0987189 | 4.9010417 | false |
| 11 | 2.8280904 | 0.7077143 | 2.6666667 | 0.2256779 | 3.1349007 | 5.1328125 | false, links |
| mean | 2.8935379 | 0.7239228 | 2.8888889 | 0.2244249 | 3.0945238 | 5.2649740 | bits, writes, false, links |
