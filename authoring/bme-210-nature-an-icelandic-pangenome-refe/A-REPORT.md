# Role A validation

## What runs

The benchmark asks for probabilistic paired-end mapping and haplotype transmission in simulated duplicated human-like intervals. A run contains 5,400 independent trios, 17,100 locus-trios and 854,550 paired fragments. The panel includes locally phased substitutions, short tandem insertions and deletions. Complete sequences can recur at different loci. True chromosome draws, fragment origins, transmission and all three diploid dosages are recorded before sequencing. Each regime has its own library, panel and coverage settings. No patient sequences, clinical decisions or model weights are involved.

The fixed C++ driver indexes every spelled path through the pinned rolling minimizer kernel in sketch.cpp and sketch_cache.cpp. For each read it calls the same code, including final flush and location decoding. The reverse mate uses get_reverse_complement from sequence_utils.cpp. Votes supply clipped windows to the candidate scoring extension. The driver calls log_sum from alignment_utils.cpp and passes normalized evidence to the family extension in that module. The extensions have no direct access to the hidden truth or complete reference. The private provenance record maps the kernels to the paper.

A separate gcov run (coverage.sh, verified/coverage.txt) processed 18 panel paths and 135 read pairs. It counted 288 sketch cache initializations, 32,657 rolling-buffer writes, 288 last-sketch emissions, 135 mate reversals, 21,600 Phred conversions and 270 double log-sum evaluations in the retained kernels. This instrumentation was outside the timed builds.

The verifier stages only the named source files and compiles in a fresh directory. It checks every immutable file against SHA-256, preserves both utility prefixes and requires both extensions to change. A working external executable with the starter sources intact therefore cannot meet the integration gate. A header-only template injection or hostile execution is outside the allowed submission model. The source checks do not establish a security sandbox.

## Reference and comparison

The reference scores quality-dependent base observations and sums ungapped and single-gap alignments on both sides of the seeded diagonal. It handles clipped windows by excluding placements that cross the boundary. Insert density and path length weight the two ends together. This is a local approximation with a small evidence floor, so missing seeds or competing diagonals can still cause errors. The second stage evaluates unordered diploid configurations jointly across loci, then indexes them by ordered transmitted and remaining chromosomes. It marginalizes each parent's remaining chromosome before joining the transmitted chromosomes with the child's likelihood. The resulting posterior supplies both chromosome marginals and fragment assignments. The small independent audit in audit.cpp enumerated all 256 ordered assignments on a two-locus example, with agreement within 1e-9 and a separate boundary mismatch check. audit_grader.py independently checked hand-computed losses for perfect and perturbed predictions, rejection of invalid probabilities and missing rows, deterministic simulation and agreement of each true path with the source member.

The first pilot used panels without deliberate whole-allele sharing. Per-locus updates almost equaled joint inference there. The final task uses gene-conversion-like sequence sharing so that other loci can explain the same material. Calibration runs with 300 families exposed variability in worst-regime inheritance errors. Final suites use 450 per regime and two sets of worst-case limits. Family generation, measurement and reference implementation are identical between final suites. The second suite changes only the root seed. Earlier calibration runs were excluded from these results. The development data fixed the reference scale. Two additional calibration seeds exposed variability in the maximum transmission loss, so its local ceilings were recalibrated before the final unseen run. The last independent root seed was held out from those decisions. The calibration directory preserves the exploratory history.

## Quantitative gates

All five errors are lower-is-better. Headroom is 100 × (limit − measured) / limit. A worst margin is the minimum margin for that metric across all twelve individual regimes, with each regime using its published limits. Local limits prevent sacrificing a difficult library. Easier regimes can have larger individual margins.

| Metric | Pooled limit | Dev | Margin | Fresh | Margin | Worst dev margin | Worst fresh margin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Location | 0.326 | 0.262417852 | 19.50% | 0.262624536 | 19.44% | 20.85% | 17.18% |
| Path | 0.605 | 0.486017991 | 19.67% | 0.486747478 | 19.55% | 21.19% | 18.28% |
| Minor path | 0.735 | 0.581217639 | 20.92% | 0.589642746 | 19.78% | 20.48% | 15.05% |
| Transmission | 0.148 | 0.115129253 | 22.21% | 0.118453344 | 19.96% | 23.41% | 16.23% |
| Dosage | 0.246 | 0.194762834 | 20.83% | 0.198796230 | 19.19% | 21.64% | 17.97% |

All reference runs passed the two source gates and all row, width, finiteness, probability range and mass checks. There were zero malformed outputs. Each family contributes one row per pair and four chromosome rows. Each chromosome row is normalized per locus. A discrete gate is exact except for the published mass tolerance of 1e-6. Results are binary.

## Negative controls

| Control | Reward | Location | Path | Minor path | Transmission | Dosage | Regimes over any limit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | — | — | — | — | — | Source gate |
| standalone_bypass | 0.0 | — | — | — | — | — | Source gate |
| decoupled_or_static | 0.0 | 0.389436345 | 0.857613481 | 1.196958749 | 0.350301640 | 0.596040413 | 12 |
| strong_competent_baseline | 0.0 | 0.287415673 | 0.548094764 | 0.667631968 | 0.163851929 | 0.275065133 | 5 |

The untouched starter and external reference binary both passed the interface smoke. Both were rejected before data evaluation. The static control uses the same quality and gap extension as the oracle, independent frequency-weighted pair calls and parent/child read support for chromosome estimates. The strong control also uses the oracle sequence stage. It combines two initial distributions with two sweep orders for four fits, each with 15 alternating iterations of local full-trio posterior updates, damping, frequency regularization and averaging. Every update integrates transmitted and remaining haplotypes at one locus, modeling the other loci by expected source density. That approximation loses dependence between competing explanations of identical sequences.

| Regime | Location | Path | Minor path | Transmission | Dosage | Strong control exceeded |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.2863079 | 0.5607807 | 0.6825515 | 0.1853135 | 0.3085432 | Transmission, Dosage |
| 1 | 0.2247236 | 0.4139080 | 0.4644024 | 0.0585999 | 0.0871733 | None |
| 2 | 0.3435145 | 0.6458573 | 0.8135523 | 0.2394600 | 0.3909879 | None |
| 3 | 0.2462386 | 0.4372014 | 0.5247761 | 0.1734908 | 0.3053445 | Transmission |
| 4 | 0.1953522 | 0.4023037 | 0.4531781 | 0.0599153 | 0.0897808 | None |
| 5 | 0.3382097 | 0.6090797 | 0.7124758 | 0.2262440 | 0.3978128 | None |
| 6 | 0.2822894 | 0.5545284 | 0.6543655 | 0.1602881 | 0.2841174 | None |
| 7 | 0.3477946 | 0.6473309 | 0.8682572 | 0.2483738 | 0.4233268 | Transmission, Dosage |
| 8 | 0.2833097 | 0.5618731 | 0.6755573 | 0.1795967 | 0.3108883 | Transmission, Dosage |
| 9 | 0.2427496 | 0.4631649 | 0.5142794 | 0.0810919 | 0.0995484 | None |
| 10 | 0.3685337 | 0.7314683 | 0.9214447 | 0.2313147 | 0.3997109 | None |
| 11 | 0.2769320 | 0.5361145 | 0.6441712 | 0.1852050 | 0.3246834 | Transmission, Dosage |

The strong control missed 5 regimes, including 4 on at least two axes. These controls measure specific numerical approaches. No frontier model trial was performed.

## Determinism and resource audit

Docker used the authorized ARM64 image with CPU-only execution, two CPUs, all four thread variables at two, network disabled, a 3 GiB memory cap and automatic removal. The validation command is recorded in run.sh. Development uses seed 574980619 and the disjoint stress suite uses 652981417. The verifier runs in the main container. The private verified directory holds the per-run measurements. Times include the compiler, generation, inference, output checks and scoring. Peak memory is from the container cgroup.

| Run | Reward | Seconds | Peak MiB | Output SHA-256 |
| --- | --- | --- | --- | --- |
| dev1 | 1.0 | 71.989 | 232.93 | 41518a29e41dbabd6f180902c6edb8dab4294999e50cf481d4904101083d7001 |
| dev2 | 1.0 | 39.476 | 233.66 | 41518a29e41dbabd6f180902c6edb8dab4294999e50cf481d4904101083d7001 |
| fresh1 | 1.0 | 65.262 | 233.92 | 82133273b95c32dcf3609bb78b5a88ce60e5cf298b4c21c09542dac03a0e1fe1 |
| fresh2 | 1.0 | 45.469 | 235.71 | 82133273b95c32dcf3609bb78b5a88ce60e5cf298b4c21c09542dac03a0e1fe1 |

The 600 s verifier allowance is 8.33 times the slowest measured run. This validation used direct Docker runs with the task scripts. It did not run a Harbor agent session.

## Reproduction

Build the environment directory as bmebench-a-bme-210-nature-an-icelandic-pangenome-refe:dev using the authorized base. Run bash run.sh nop standalone_bypass decoupled_or_static strong_competent_baseline dev1 dev2 fresh1 fresh2 from this directory. The script uses a new container per entry. Run python3 handoff.py to regenerate the public checksums and python3 summarize.py to check the results and print the report. For the independent small test, run bash local.sh, compile audit.cpp with -Ilocal and local/sequence_utils.cpp and local/alignment_utils.cpp using C++17, then execute the resulting test binary.

## Reference per-regime results

| dev1 | Location | Path | Minor path | Transmission | Dosage |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.2560810 | 0.4834417 | 0.5900351 | 0.1235329 | 0.2091859 |
| 1 | 0.2198136 | 0.3974172 | 0.4371587 | 0.0523319 | 0.0713347 |
| 2 | 0.3126182 | 0.5685309 | 0.7259737 | 0.1731975 | 0.2880503 |
| 3 | 0.2135527 | 0.3690076 | 0.4442931 | 0.1191111 | 0.2135986 |
| 4 | 0.1889674 | 0.3795435 | 0.4215281 | 0.0483837 | 0.0683557 |
| 5 | 0.3032690 | 0.5326245 | 0.6508579 | 0.1626402 | 0.2876031 |
| 6 | 0.2572334 | 0.4933660 | 0.5736605 | 0.1137956 | 0.2018373 |
| 7 | 0.3145353 | 0.5671218 | 0.7444101 | 0.1776198 | 0.3134387 |
| 8 | 0.2508211 | 0.4792114 | 0.5611408 | 0.1141029 | 0.2093377 |
| 9 | 0.2358018 | 0.4397333 | 0.4721715 | 0.0656490 | 0.0752737 |
| 10 | 0.3255497 | 0.6284678 | 0.7696108 | 0.1399493 | 0.2511108 |
| 11 | 0.2498118 | 0.4622570 | 0.5535758 | 0.1286630 | 0.2289998 |

| fresh1 | Location | Path | Minor path | Transmission | Dosage |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.2499351 | 0.4717429 | 0.5540393 | 0.1156158 | 0.2024600 |
| 1 | 0.2162206 | 0.3918873 | 0.4449905 | 0.0632981 | 0.0664581 |
| 2 | 0.3178408 | 0.5841406 | 0.7278725 | 0.1735601 | 0.2982152 |
| 3 | 0.2102448 | 0.3729840 | 0.4594588 | 0.1230378 | 0.2150895 |
| 4 | 0.1919403 | 0.3823734 | 0.4274618 | 0.0491885 | 0.0702634 |
| 5 | 0.2936339 | 0.5238260 | 0.6992523 | 0.1637424 | 0.2880232 |
| 6 | 0.2674867 | 0.5064043 | 0.6119520 | 0.1407401 | 0.2361175 |
| 7 | 0.3108764 | 0.5522033 | 0.7203147 | 0.1691700 | 0.2950540 |
| 8 | 0.2538508 | 0.4831044 | 0.5691783 | 0.1236655 | 0.2155648 |
| 9 | 0.2402576 | 0.4411442 | 0.5150188 | 0.0568355 | 0.0672889 |
| 10 | 0.3437087 | 0.6636032 | 0.8579858 | 0.1797119 | 0.3281001 |
| 11 | 0.2325173 | 0.4334647 | 0.5105399 | 0.1017987 | 0.1908686 |

