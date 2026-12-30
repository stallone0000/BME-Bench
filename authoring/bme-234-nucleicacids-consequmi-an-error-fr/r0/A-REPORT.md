# Role A engineering report

## Scope and hot path

The task audits the stability of a fixed nanopore caller under increasing read depth. It uses actual aligned human chromosome 20 observations from the pinned engine. The engineered problem is to retain an unweighted subset of resampling paths for downstream review. The prescribed support function is an engineering surrogate for neural inference. The benchmark concerns reproducibility within a read bin. It makes no claim of original molecule truth, clinical accuracy or performance of the published trained models. PROVENANCE.md records the seed repository's narrower role and the license.

In each of 200 windows, 192 read permutations give five nested depths and one shared full bin. The pipeline therefore evaluates 192,200 calls per suite. A window contains 18–48 whole spanning reads and 130–205 major sites plus insertion columns. Each of ten acquisition regimes has two stochastic crops from each of ten loci. The interval band, depth vector and strand-dependent arrival rate vary by regime. The realized sample can include repeats, entire deletion runs, mixed strand representation, and length-unstable alignments. The arrays contain neither read IDs nor BAM headers.

The original count postprocessor assigns parent depth and strand-specific deletion counts to packed minor sites. The solver implements the probability projection inside that encoder. The upstream haploid decoder then determines the symbols. Its new compression method must recover 40 diagnostics per path and keep exactly 32 distinct paths through all five depths. The same indices determine all four scores. A different subset per depth would erase the transition information. Only one tiny shape check is exposed.

A separate verifier process regenerates the evidence from read codes and independent ballot counts. It checks every gapped symbol and confidence, and every path's full diagnostic array. Its banded dynamic program independently measures global edit distances. No submitted score is trusted. A private cross-check matched the verifier and oracle on 400 random gapped panels, with a third full dynamic program for small widths. The verifier locks the original method prefixes and pipeline, requires both extensions, and launches the workspace only via the integrated entry point.

## Reference and mechanical controls

The CPU reference uses an edit frontier and joint optimization of centered, standardized diagnostic vectors. The search maintains incremental Gram products. It takes steepest exchanges, tests coupled disjoint pairs from a shortlist of 300 moves and perturbs converged designs between restarts. It retains the best design across 80 rounds. The reference has no regime labels, seed access or per-window lookup. Performance is empirical. No optimality or blind agent failure is asserted.

All controls were run against the shipped development seed in clean containers. The bypass installs a complete implementation in a separate directory and passes its own smoke check. The static control keeps a stratified sample ordered by mean whole-bin edit distance. The strong control shares the reference's exact numerical front end and uses all 40 standardized coordinates. It performs 96 starts with seeded greedy completion and exhaustive best-improving single exchanges until convergence. This isolates selection quality from interface or diagnostic errors.

| Control | Full | Length | Change | Support | Regimes over ≥1 / ≥2 local limits | Reward |
|---|---:|---:|---:|---:|---:|---:|
| nop | missing extension | — | — | — | unscored | 0.0 |
| standalone_bypass | missing extension | — | — | — | unscored | 0.0 |
| decoupled_or_static | 0.108958352 | 0.054007906 | 0.113838593 | 0.127371889 | 10 / 10 | 0.0 |
| strong_competent_baseline | 0.012584953 | 0.011486513 | 0.014193764 | 0.013792637 | 7 / 4 | 0.0 |

The strong baseline exceeded pooled limits for full-bin error, next-depth change, support uncertainty. Regime IDs are one-based below.

| Regime | Full | Length | Change | Support | Missed local limits |
|---|---:|---:|---:|---:|---|
| 1 | 0.011528982 | 0.011748878 | 0.013186850 | 0.013540643 | support uncertainty |
| 2 | 0.013712257 | 0.012545141 | 0.013266971 | 0.014760683 | full-bin error, support uncertainty |
| 3 | 0.012355971 | 0.010844566 | 0.013889730 | 0.012588297 | none |
| 4 | 0.010559533 | 0.008002051 | 0.011446983 | 0.011969506 | none |
| 5 | 0.009816696 | 0.008246436 | 0.010990361 | 0.014446620 | support uncertainty |
| 6 | 0.012488585 | 0.010587347 | 0.015905937 | 0.014936826 | support uncertainty |
| 7 | 0.012516646 | 0.010669087 | 0.014779645 | 0.012813134 | none |
| 8 | 0.014269968 | 0.014456313 | 0.016507012 | 0.013495477 | full-bin error, next-depth change, support uncertainty |
| 9 | 0.014656317 | 0.012434007 | 0.015888487 | 0.013689891 | full-bin error, support uncertainty |
| 10 | 0.013944571 | 0.015331307 | 0.016075659 | 0.015685294 | full-bin error, support uncertainty |

## Reproducibility and limits

Harbor 0.28.0 parsed task.toml locally. Docker built the specified development tag from the authorized ARM64 image. The private trial script runs with network disabled, two CPUs, four thread environment limits of two, no GPU and a 3 GiB container ceiling. The verifier pins its numerical libraries to one thread. The private seed substitution changes only the generator argument in a disposable copy of the verifier. The solver stays unchanged. Every pair below had identical pooled and per-regime results at full precision.

The first seed is shipped. The second independently resampled windows, read sets and paths after the algorithm was fixed. The final seed was reserved until after both the algorithm and thresholds were fixed. All suites use the same underlying empirical tiles, so this tests resampling generalization within a dataset.

| Seed | Run | Grade seconds | Peak MiB | Reward |
|---|---:|---:|---:|---:|
| 231950 | 1 | 24.189 | 161.38 | 1.0 |
| 231950 | 2 | 23.185 | 161.66 | 1.0 |
| 56374291 | 1 | 24.521 | 162.81 | 1.0 |
| 56374291 | 2 | 21.456 | 164.49 | 1.0 |
| 80320913 | 1 | 24.120 | 172.87 | 1.0 |
| 80320913 | 2 | 23.373 | 172.28 | 1.0 |

Grade times include the integrated solver and reference checks. They exclude image startup, the initial native build and the smoke check. The largest measured grading time gives 24.5× headroom against 600 seconds. Peak memory comes from cgroup memory.peak.

The margin for a lower-is-better score is 100 × (limit − observed) / limit. Each cell shows the score followed by this percentage. The second local limit applies jointly to length and change through their maximum.

| Axis | Limit | Dev | Stress | Held out |
|---|---:|---:|---:|---:|
| full-bin error | 0.01155 | 0.00921983 (20.17%) | 0.00888617 (23.06%) | 0.00894839 (22.52%) |
| length drift | 0.01195 | 0.00955489 (20.04%) | 0.00930877 (22.10%) | 0.00958223 (19.81%) |
| next-depth change | 0.01315 | 0.01083503 (17.60%) | 0.01053885 (19.86%) | 0.01057158 (19.61%) |
| support uncertainty | 0.01105 | 0.00905726 (18.03%) | 0.00889051 (19.54%) | 0.00842839 (23.72%) |
| worst full | 0.0134 | 0.01082850 (19.19%) | 0.01113776 (16.88%) | 0.01061243 (20.80%) |
| worst length or change | 0.01645 | 0.01386830 (15.69%) | 0.01344622 (18.26%) | 0.01247839 (24.14%) |
| worst support | 0.0132 | 0.01091503 (17.31%) | 0.01041374 (21.11%) | 0.01041717 (21.08%) |

The two middle regime tests use the same ceiling. For transparency, the separate maxima follow.

| Seed | Maximum length | Maximum change |
|---|---:|---:|
| 231950 | 0.01386830 (15.69%) | 0.01375380 (16.39%) |
| 56374291 | 0.01211325 (26.36%) | 0.01344622 (18.26%) |
| 80320913 | 0.01209359 (26.48%) | 0.01247839 (24.14%) |

Discrete gates have no slack. Every window required the exact call grid, all confidence and diagnostic errors within 1e-8, and exactly 32 valid unique path IDs. Each successful run passed 200 of 200 windows. Full score vectors and control failures are retained in results/. To repeat from this directory, build the task environment under the required tag then run ./trial oracle 231950 or replace oracle with the control name. The temporary tag is removed after verification.
