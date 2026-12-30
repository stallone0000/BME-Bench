# Role A engineering and validation report

## Kernel and evidence flow

The unit is a masked, localized long-read family block. The simulation emits noisy nucleotide strings for insertion, deletion, tandem copy and inversion branches, with one to three linked tiles per molecule. Masked sequence is omitted. A labeled graph receives candidate sequences and every retained read tile. A call must produce parental chromosome paths with intact inheritance and calibrated genotype and phase probabilities. Resolving uncertainty in the two parental transmissions affects both children at all sites. Early dosage calls can discard linkage information needed to identify which chromosome a second child inherited.

The environment contains the pinned repository's MIT-licensed graph assembly library. Its scalar alignment source is byte-identical and its entire original graph implementation precedes the extension marker. The new driver runs AlignmentEngine::Align, Graph::AddAlignment and TopologicalSort before calling Graph::Evidence on each graph. The oracle obtains the graph multiple alignment and follows its sequence labels to recover the retained DNA. Only two normalized numbers per measurement cross into Graph::Resolve. Existing alignment ties do not change those recovered strings. The verifier hashes the driver, build, headers, immutable translation units and graph prefix and rebuilds. A preinstalled independent caller is overwritten. See PROVENANCE.md for the pinned files and paper mapping.

The reference sums the possible single-gap placements and substitution emissions, accounting for missing flanks and allele aliasing. It evaluates the coupled diploid likelihood for each intact sibling transmission pattern. A scaled second-order forward pass integrates over four parental bits per site. A fixed RNG draws 1,024 posterior paths by backward sampling. Joint draws estimate dosage and conditional cis probabilities. Iterative whole-chromosome orientation and constrained minimum-risk projection trade genotype errors against haplotype Hamming loss. Full path enumeration at 14 sites would require 4 × 16^14 joint hypotheses. The small exhaustive audit in check-dp checks all 4 × 8^4 assignments at three sites, including incomplete bridges and split molecules. Maximum absolute difference in log evidence was 5.33e−15.

This is a kernel task on generated local sequences. It does not evaluate whole-genome discovery, read mapping or real patient performance. The supplied paper uses pedigree concordance in evaluation. The task also uses family structure during inference.

## Regimes

Each regime draws independent templates, founder paths, transmissions, reads, molecule disruptions, strand-normalized endpoint truncation, alias and base errors. Sampling weights and affected sites vary between individuals and blocks.

| ID | Dominant conditions |
|---|---|
| 1 | Balanced coverage with mixed alleles |
| 2 | Sparse coverage and short links |
| 3 | Both parents undercovered |
| 4 | Parent-heavy sampling with repeat ambiguity and disrupted links |
| 5 | Repeat-rich, extensive clipping and allele aliasing |
| 6 | High molecule disruption and many three-site links |
| 7 | Short-span sampling and patchy site loss |
| 8 | High local gap and substitution rates, clipped ends |
| 9 | Lower alternate frequency with long noisy bridges |
| 10 | Strong local coverage dropout and clipping |
| 11 | Repeat-rich parental dropout and disrupted molecules |
| 12 | Sparse second child, heterogeneous depth |

## Mechanical checks

The published suite has 800 blocks per regime and seed 218164. A first calibration using this suite alone showed excessive variance in conditional phase margins when tested on other seeds. The final group limits use four calibration suites (218164, 87199301, 157039283 and 474031211, with 800, 800, 800 and 1,600 blocks per regime). For each loss we took the smaller of the four-suite arithmetic mean divided by 0.805 and the development value divided by 0.762, rounded to four decimals. The four pooled thresholds did not change. Only the limits changed during this calibration. All four calibration suites pass under the final limits. On replay of the archived losses, two individual calibration margins outside development fell outside 15–24% (24.27% and 14.08% for Cis). These pilot sets are excluded from independent validation.

After freezing the limits we used seed 801275413 with 1,450 blocks per regime (17,400 independent blocks) as a fresh stress suite. Only the generator seed and count are replaced in a temporary verifier copy by verifyfresh. Each pair of clean Docker runs had identical scores for every group and axis. All final logs are under final/. The dev and stress runs and all controls use the final build and thresholds.

Build used the requested ARM64 base and development tag with networking disabled. The private run script uses two CPUs, a 2,900 MiB cgroup limit, no GPU, all four requested two-thread variables and automatic removal. Times include solution installation where applicable, compilation, generation, inference and scoring. Peak is cgroup memory.peak over the entire container including file cache. These are direct Docker checks using the Harbor entry points.

| Run | GErr | GBrier | Path | Cis | Reward | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 0.138196 | 0.190151 | 0.092629 | 0.090957 | 1.0 | 49 | 302.5 |
| dev2 | 0.138196 | 0.190151 | 0.092629 | 0.090957 | 1.0 | 48 | 302.5 |
| validation1 | 0.137915 | 0.190112 | 0.091848 | 0.089306 | 1.0 | 83 | 540.6 |
| validation2 | 0.137915 | 0.190112 | 0.091848 | 0.089306 | 1.0 | 87 | 540.7 |
| nop | 0.613950 | 0.652417 | 0.391368 | 0.250000 | 0.0 | 36 | 276.5 |
| standalone_bypass | 0.613950 | 0.652417 | 0.391368 | 0.250000 | 0.0 | 52 | 276.6 |
| decoupled_or_static | 0.159676 | 0.218904 | 0.132878 | 0.250000 | 0.0 | 42 | 291.9 |
| strong_competent_baseline | 0.159676 | 0.218904 | 0.121703 | 0.185631 | 0.0 | 50 | 297.6 |

The 600 s verifier budget is 6.90 times the slowest reference run including the expanded stress set.

## Headroom

All losses are minimized. Percent headroom is 100 × (limit − loss) / limit. Pooled limits in column order are 0.170, 0.234, 0.114 and 0.112. Group thresholds are in the public contract. All 48 group checks and all four pooled checks must pass together. Raw full-precision values are in the corresponding log files.

| Dataset and group | GErr % | GBrier % | Path % | Cis % |
|---|---:|---:|---:|---:|
| Dev pooled | 18.71 | 18.74 | 18.75 | 18.79 |
| Dev 1 | 20.67 | 20.54 | 19.78 | 18.58 |
| Dev 2 | 17.88 | 18.49 | 17.93 | 18.50 |
| Dev 3 | 20.04 | 20.08 | 20.58 | 23.83 |
| Dev 4 | 17.60 | 17.98 | 16.93 | 17.14 |
| Dev 5 | 19.96 | 19.81 | 19.68 | 19.00 |
| Dev 6 | 18.41 | 19.54 | 18.38 | 17.54 |
| Dev 7 | 19.48 | 19.49 | 18.94 | 19.24 |
| Dev 8 | 19.38 | 19.70 | 19.58 | 20.53 |
| Dev 9 | 18.69 | 18.69 | 18.48 | 16.54 |
| Dev 10 | 20.17 | 20.04 | 20.39 | 20.04 |
| Dev 11 | 19.57 | 20.00 | 19.57 | 22.29 |
| Dev 12 | 18.72 | 18.52 | 18.78 | 17.95 |
| Stress pooled | 18.87 | 18.76 | 19.43 | 20.26 |
| Stress 1 | 18.07 | 18.92 | 18.66 | 20.74 |
| Stress 2 | 21.24 | 20.40 | 21.31 | 20.14 |
| Stress 3 | 20.91 | 20.15 | 19.74 | 18.98 |
| Stress 4 | 20.35 | 20.08 | 21.66 | 21.88 |
| Stress 5 | 18.89 | 18.40 | 19.52 | 19.72 |
| Stress 6 | 18.03 | 18.65 | 17.69 | 21.93 |
| Stress 7 | 19.79 | 19.62 | 21.21 | 24.06 |
| Stress 8 | 19.17 | 19.71 | 20.76 | 21.04 |
| Stress 9 | 20.94 | 20.98 | 20.99 | 25.21 |
| Stress 10 | 19.76 | 19.95 | 19.51 | 18.61 |
| Stress 11 | 18.56 | 18.81 | 18.66 | 18.95 |
| Stress 12 | 18.65 | 18.85 | 18.90 | 20.03 |

Dev group margins span 16.54% to 23.83%. 48 of 48 lie in the target band.
Stress group margins span 17.69% to 25.21%. 46 of 48 lie in the target band.

All four pooled axes and every individual GErr, GBrier and Path check have 15–24% headroom in both suites. All 48 individual dev checks meet that band. In the independent suite two Cis checks exceed the target slightly (group 7 at 24.06% and group 9 at 25.21%). No limit has less than 15% or more than 28% headroom. Conditional Cis uses only pairs of true heterozygotes and has higher between-seed variance. The final limits were kept fixed after the fresh test. Discrete checks require valid dimensions, finite probabilities, probability sums within tolerance, diploid binary paths and intact inheritance in every block. All reference runs had zero violations. No percentage slack applies to those checks. test_metrics.py separately checked malformed outputs, global swaps, phase changes and exact threshold agreement with the contract.

## Discrimination

The untouched starter emits reference paths and uninformative probabilities. The bypass installs and smoke-tests a separate allele-distance caller without extending the engine. The rebuild restores the starter, producing the same score. The static control uses full sequence emission likelihoods and joint Mendelian single-site inference over all sibling transmissions, followed by minimum expected dosage loss. The strong control adds read-backed phasing conditional on these calls. It uses the same clipped DNA emissions, full three-site split-aware molecule factors and exact forward integrals as the oracle, then posterior draws, chromosome medoid selection and tempered conditional phase probabilities. Its limitation is the irreversible separation of dosage inference from linkage. All four controls compile and pass schema checks.

| Control | Failed pooled axes | Groups with ≥1 failure | Groups with ≥2 failures | Reward |
|---|---|---:|---:|---:|
| nop | GErr, GBrier, Path, Cis | 12 | 12 | 0.0 |
| standalone_bypass | GErr, GBrier, Path, Cis | 12 | 12 | 0.0 |
| decoupled_or_static | Path, Cis | 12 | 12 | 0.0 |
| strong_competent_baseline | Path, Cis | 12 | 10 | 0.0 |

| Strong group | GErr | GBrier | Path | Cis | Failed |
|---|---:|---:|---:|---:|---|
| 1 | 0.134837 | 0.188900 | 0.102315 | 0.165342 | GErr, GBrier, Path, Cis |
| 2 | 0.143157 | 0.199870 | 0.110020 | 0.170342 | GErr, GBrier, Path, Cis |
| 3 | 0.155504 | 0.213020 | 0.118480 | 0.176066 | GErr, GBrier, Path, Cis |
| 4 | 0.132374 | 0.184361 | 0.101780 | 0.174493 | Path, Cis |
| 5 | 0.208945 | 0.279628 | 0.157954 | 0.214508 | Cis |
| 6 | 0.114098 | 0.158973 | 0.088263 | 0.149287 | Path, Cis |
| 7 | 0.213098 | 0.285217 | 0.162816 | 0.217210 | Cis |
| 8 | 0.141639 | 0.196394 | 0.108452 | 0.170853 | Path, Cis |
| 9 | 0.110654 | 0.158885 | 0.079589 | 0.168320 | Path, Cis |
| 10 | 0.201922 | 0.269290 | 0.155433 | 0.209351 | Path, Cis |
| 11 | 0.187915 | 0.256381 | 0.142546 | 0.196803 | Path, Cis |
| 12 | 0.172175 | 0.236142 | 0.132936 | 0.204908 | Path, Cis |

The status counts groups failing at least two axes. No live frontier-model trial was conducted. These controls provide measured discrimination against the specified implementations only. No B or C report existed at intake.

