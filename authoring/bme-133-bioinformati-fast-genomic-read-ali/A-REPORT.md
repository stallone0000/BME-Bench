# Role A repair of paired alignment export

## Why the objective changed

The prior single-price policy stayed within 1.109 times every original oracle cost on the older calibration. The 93% policy, fixed greedy and archived adaptive policy passed the independent review. Retaining mass alone permits systematically overrepresenting one homolog or a small set of alternative gap placements. A downstream consumer that renormalizes the list sees this as biased evidence. The new T and V costs measure that change directly at the locus and mate levels. A and U still meter the actual paired records and materialized rows. J and M measure omitted support before conditioning. Every submitted list is checked independently of its order.

## Execution and reference

The CPU-only C/C++ mapper builds a packed index from oriented capture DNA, performs the original queued two-pass interval search and sampled suffix recovery, checks unconverted bases and uses upstream orientation and insert scores. Both extension points are compiled below frozen upstream units. The fixed driver constructs all admissible windows and resolves returned indices. The scorer independently reconstructs eligibility and computes forward partitions over all legal paths. All inputs are synthetic. See PROVENANCE.md for exact source correspondence.

The reference computes backward partitions and suffix maxima in both states, enumerates competitive paths, merges duplicate strings and rescores in both states. It builds nested lists per locus using joint mass and endpoint deficits. It considers common fractions of the full conditional mass across homologs and evaluates the resulting lists with their global normalizers, row reuse and both distortion costs. The extra cost for locus distortion exceeding 0.01 discourages large individual shifts. The search is approximate and uses no knowledge of the generator, future pairs or regime identity. No claim of global optimality is required.

The verifier uses the sum of positive probability excesses to compute total variation. Missing keys have zero exported support. A separate exhaustive test in tv/projection.cpp enumerates all legal pairs on two small loci with two shared states and compares the direct half-L1 calculation and all other metrics against the actual scorer, including a reused row. All six agree within 1e-12. See tv/unit.log for the comparison and public smoke result.

## Frozen Docker verification

Each suite has 12 processes of 40 panels × 24 pairs. The development base seed is 347817. The independent seed 68712007 was drawn after freezing the task. Only the base seed changes. Each regime mixes dispersed gaps, repeat-centered gaps and a boundary substitution in a homolog. tv/profile.sh checks the length and duplicate-window profile. Public fractions define workload coverage. Exact families and seeds stay private.

| Run | Checks | Reward | Verifier seconds | Peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 25/25 | 1.0 | 41.557 | 202.14 |
| dev2 | 25/25 | 1.0 | 44.873 | 192.62 |
| unseen1 | 25/25 | 1.0 | 43.821 | 207.06 |
| unseen2 | 25/25 | 1.0 | 46.784 | 207.08 |

The two results.json files per suite match byte for byte. Minimum verifier timeout ratio is 12.82×. The largest memory.peak across reference and control runs was 217141248 bytes. Runs used Docker on ARM64 with two CPUs, 3 GiB, zero GPU slots, no network and automatic removal. Times cover tests/test.sh including compilation. The solver installation is separate.

Reserve is 100 × (1 − cost / ceiling). Worst means the largest regime average for each column independently.

| Axis | Ceiling | Dev | Reserve | Unseen | Reserve |
|---|---:|---:|---:|---:|---:|
| pooled_J | 0.171 | 0.1396574670 | 18.329% | 0.1307219603 | 23.554% |
| pooled_M | 0.0496 | 0.0414741576 | 16.383% | 0.0380019743 | 23.383% |
| pooled_A | 19 | 15.1384548611 | 20.324% | 15.1431423611 | 20.299% |
| pooled_U | 14.5 | 11.6518229167 | 19.643% | 11.5387152778 | 20.423% |
| pooled_T | 0.00157 | 0.0012273330 | 21.826% | 0.0012077983 | 23.070% |
| pooled_V | 0.0598 | 0.0491403840 | 17.825% | 0.0457249007 | 23.537% |
| worst_J | 0.365 | 0.2966175457 | 18.735% | 0.2941641450 | 19.407% |
| worst_M | 0.102 | 0.0830945209 | 18.535% | 0.0838644518 | 17.780% |
| worst_A | 21.5 | 17.1802083333 | 20.092% | 17.0218750000 | 20.828% |
| worst_U | 19.4 | 15.5218750000 | 19.990% | 15.3645833333 | 20.801% |
| worst_T | 0.00224 | 0.0017484273 | 21.945% | 0.0017306076 | 22.741% |
| worst_V | 0.108 | 0.0882603923 | 18.277% | 0.0890563369 | 17.540% |

Discrete requirements are exact. Each run validated 11,520 lists of 1–64 unique triples, eligible loci, legal endpoints, complete consumption, band width, gap adjacency, framing and frozen units. No slack applies to validity. The 25 checks cover the build, twelve complete streams and twelve numeric bounds.

## Controls

The exact review policies reside under a-controls/frozen. The static control selects the central gap at the first hit. The standalone driver runs separately on the smoke input and fails immutable-source checks. The strong control uses full two-state partitions, best-first path search up to 24 per state, deduplication and joint rescoring, stopping at 93% or 18 picks. Greedy caps pairs at nine and rows at eight. Adaptive is the unchanged archived winner. Budgeted and conservative lower its target to 9.35 and 8.25. Joint uses the 8.25 target and 0.035 marginal bonus. TV is a new control using the same path search, exact global distortion and work scoring of every single-edge addition, a damped locus penalty during construction and the best evaluated export along that trajectory. These variants share code.

| Control | Passed | Failed | Reward | Failed bounds or prerequisite | Regimes over ≥2 worst caps |
|---|---:|---:|---:|---|---:|
| nop | 1 | 24 | 0.0 | empty lists | — |
| standalone-bypass | 0 | 25 | 0.0 | fixed driver | — |
| naive | 17 | 8 | 0.0 | pooled_J, pooled_M, pooled_T, pooled_V, worst_J, worst_M, worst_T, worst_V | 12 |
| strong-competent-baseline | 18 | 7 | 0.0 | pooled_J, pooled_M, pooled_T, pooled_V, worst_M, worst_T, worst_V | 12 |
| greedy | 17 | 8 | 0.0 | pooled_J, pooled_M, pooled_T, pooled_V, worst_J, worst_M, worst_T, worst_V | 12 |
| adaptive | 19 | 6 | 0.0 | pooled_J, pooled_T, pooled_V, worst_J, worst_T, worst_V | 2 |
| budgeted | 18 | 7 | 0.0 | pooled_J, pooled_T, pooled_V, worst_J, worst_M, worst_T, worst_V | 2 |
| conservative | 17 | 8 | 0.0 | pooled_J, pooled_M, pooled_T, pooled_V, worst_J, worst_M, worst_T, worst_V | 5 |
| joint | 17 | 8 | 0.0 | pooled_J, pooled_M, pooled_T, pooled_V, worst_J, worst_M, worst_T, worst_V | 12 |
| tv | 23 | 2 | 0.0 | pooled_T, worst_T | 0 |

Regime diagnostics compare each regime mean with the six worst ceilings. A dash means all six meet the ceilings. The figures below are the strong control's values.

| Regime | J | M | A | U | T | V | Over |
|---|---:|---:|---:|---:|---:|---:|---|
| short_short | 0.1918008 | 0.1139212 | 10.2552083 | 8.1510417 | 0.1047161 | 0.1464921 | MTV |
| converted_conversion | 0.1959505 | 0.1127037 | 10.7500000 | 8.6031250 | 0.1017370 | 0.1464986 | MTV |
| low_conversion_insert_tail | 0.2004132 | 0.1132171 | 10.8322917 | 8.4947917 | 0.1047199 | 0.1479118 | MTV |
| siblings_dropout | 0.1937639 | 0.1038596 | 10.6041667 | 9.1250000 | 0.0931942 | 0.1394907 | MTV |
| dropout_low_phred | 0.2321788 | 0.1299373 | 11.0708333 | 9.0916667 | 0.0956120 | 0.1663105 | MTV |
| long_gap_paralogs | 0.3579747 | 0.2456690 | 12.4000000 | 11.1416667 | 0.1825344 | 0.2722521 | MTV |
| insert_tail_long_gap | 0.1821866 | 0.1012479 | 10.2187500 | 8.4177083 | 0.0886719 | 0.1339142 | TV |
| strand_state_shift | 0.2043816 | 0.1199506 | 10.6229167 | 8.4572917 | 0.1018653 | 0.1502231 | MTV |
| repeats_long_reads | 0.2175062 | 0.1290405 | 11.4281250 | 9.0802083 | 0.1125996 | 0.1624018 | MTV |
| noisy_strand | 0.1579384 | 0.0854362 | 9.5968750 | 8.1760417 | 0.0739727 | 0.1150339 | TV |
| state_switch_repeat | 0.2355167 | 0.1252628 | 12.3000000 | 9.9531250 | 0.1217374 | 0.1736349 | MTV |
| long_mixed | 0.2259061 | 0.1309410 | 10.9729167 | 8.8572917 | 0.1099306 | 0.1657325 | MTV |

## Reproduction

From this authoring directory run `bash tv/replay.sh`, `bash tv/unit.sh` and `python3 tv/finish.py`. The first command builds bmebench-a-bme-133-bioinformati-fast-genomic-read-ali:dev from the authorized base. Remove it afterward with `docker rmi -f bmebench-a-bme-133-bioinformati-fast-genomic-read-ali:dev`. tv/release contains raw reward, timings and JSON for each named run. tv/runs holds the exploratory calibrations including the initial held-out check that passed but had insufficient reserve on worst M and V. After that check, the paralog block was extended to include recurring loss of one mate during insertions. The initial held-out seed then became a calibration seed. In a further calibration, the worst T ceiling tightened from 0.00232 to 0.00224 because the reserve exceeded 24% on seed 29477212. The second calibration on seed 82073659 showed 25.64% and 24.80% reserve on pooled M and V. Their ceilings tightened to 0.0496 and 0.0598. On seed 38749068 the old reference had only 14.12% reserve on worst T. The final reference adds a penalty for per-pair locus distortion above 0.01. The public constraints and verifier were frozen before this last reference change. The prior trials are calibration evidence only. tv/freeze.sha256 records the task before the held-out draw. PUBLIC-HANDOFF.md covers the anonymous public files. This is a Docker replay of the revised verifier. Independent Role B and native Harbor reruns remain separate reviews.
