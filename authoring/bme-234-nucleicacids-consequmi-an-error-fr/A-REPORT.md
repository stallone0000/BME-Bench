# Role A · Round 1 · Nanopore read-depth audit

## Scope and integration

This single task runs on two CPU threads and uses the same ten human nanopore tiles, source license and count and label code as Round 0. I checked the upstream commit against the pin in PROVENANCE.md and verified that the tile archive matches the archived task byte for byte. The fixed packer still sends variable major families through the upstream count postprocessor, including strand-specific missing insertion support, and calls the upstream haploid decoder. It now gives the decoder the supplied permutations as an instance attribute. The signatures and returned shapes are unchanged.

The task measures reproducibility within a real aligned read bin. Sampling regimes and archive policies are engineered stress tests. Neither the prescribed projection nor the simulated arrival process establishes original molecule truth, clinical utility or the performance of a trained model.

## What changed

- Each run covers 560 windows across four regimes. Forward or reverse enrichment at acquisition crosses with persistent or reversed strand preference during interior arrivals. Each regime covers all ten tiles with stratified 170-major-site crops and four nested depth schedules. Each window has 18 spanning reads, 144 paths, six depths and the full bin. Endpoints are balanced by construction with distinct endpoint pairs in the quality suite. Separate tests also cover repeated pairs and degenerate sizes.
- A lab exports 54 paths and permanently removes two tranches of 18. Each surviving prefix must preserve exactly the initial and held-out read distributions. Dropped paths cannot be substituted at lower capacity. One ordering determines all scores. This is offline archive planning with irreversible replay. All candidate observations are available at export.
- The first repeated ungapped call freezes a second record of the trajectory, even if later evidence disagrees. The four scores combine stopped and continuous records at all three capacities. They cover whole-bin edit agreement, length drift, next-depth changes and uncertainty. Every error has separate pooled and maximum-regime gates. No reference selection is required.
- The only public check remains the small interface fixture. The public contract specifies the complete output, state, conservation, error, aggregation, resource and reproducibility rules. It contains no seeds, hidden generator details or search instructions.

## Oracle and verifier

The reference represents each path as an edge from its first read to its last read. Three disjoint perfect matchings give the three batches. Each removal leaves a regular bipartite multigraph, so the next matching exists. The search switches alternating cycles between layers or against unused edges. It evaluates the change in all affected prefix residuals with centered Gram products, uses 14 deterministic annealing starts and retains the best joint weighted objective. The objective is a surrogate for the four scores. Optimality is not assumed.

The verifier rebuilds counts directly from observations and uses a two-row dynamic program independent of the solution's edit frontier. It checks all candidate diagnostics including discarded paths and scores only its own data. Separate probes cover original file prefixes, direct extension calls, ties, insertion families, empty calls, duplicate paths, size boundaries, endpoint balance, interleaving and a fresh process. The private scalar cross-check in r1/check.py verified all 560 development inputs and recomputed scores on 80 windows from actual ungapped strings with absolute tolerance 1e-13. Among those 11,520 paths, 11,142 repeated a call before the last depth and 2,339 subsequently changed. Additional conservation checks included 64 reads and parallel edges.

## Winner recovery and controls

There was no saved solver workspace. In a-controls/r0_winner, recover.py extracts the ten source edits from the archived rollout in trial koREJam. Applying edits.sh to copies of the archived features.py and labels.py recovers those files and both depth_audit sources. SHA256SUMS pins the recovered source. install.sh compiles it with the winning C++17 flags. On the archived task the replay earned 1.0 and 44/44. All non-resource case results matched the winning Harbor JSON exactly. Only runtime and memory measurements varied.

The winner combines SVD, fractional linear-programming starts and a native search over one unordered subset. It still passes the Round 1 integrated interface and numerical audit. Its returned order violates read conservation in every quality window and misses all four regime gates. The run completed in 167.235 seconds, well within the verifier budget. No wrapper repairs or suppresses its outputs.

The strong control uses the exact numerical front end, both replay protocols and every capacity. From 96 feasible starts it performs exhaustive steepest descent over parallel replacements, two-read cycle switches and whole-layer swaps until locally converged. It uses equal standardized block weights. The extra matched control applies the oracle's block weights to that same search. The static control uses the oracle's full search budget and enforces read representation but optimizes only the initial complete archive. The standalone control installs the implementation under a separate path and runs its own smoke check. The nop leaves the workspace untouched.

## Measured release results

Frozen development seed 20261231 and validation seed 5391419705572 used separate clean containers. The validation draw followed the task checksum freeze. A repeat of each suite reproduced every ordered ID and every numerical result. The timing below covers compilation of the independent reference and the full verifier.

| Run | Pass | Reward | Wall seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|---:|
| oracle-frozen | 39/39 | 1.0 | 80.076 | 7.49× | 440.99 |
| oracle-5391419705572 | 39/39 | 1.0 | 80.267 | 7.48× | 440.93 |
| repeat-dev | 39/39 | 1.0 | 85.678 | 7.00× | 440.71 |
| repeat-fresh | 39/39 | 1.0 | 76.317 | 7.86× | 440.81 |

Headroom is 100 × (limit − measured) / limit. Memory and timeout are hard resource guards. The four scientific errors each have pooled and worst-regime bounds.

| Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| pooled_full_bin_error | 0.03590 | 0.0289624 | 19.32% | 0.0288504 | 19.64% |
| pooled_length_drift | 0.03110 | 0.0251206 | 19.23% | 0.0251781 | 19.04% |
| pooled_next_depth_change | 0.04500 | 0.0361350 | 19.70% | 0.0361706 | 19.62% |
| pooled_support_uncertainty | 0.02970 | 0.0239428 | 19.38% | 0.0238028 | 19.86% |
| worst_regime_full_bin_error | 0.03710 | 0.0295960 | 20.23% | 0.0302284 | 18.52% |
| worst_regime_length_drift | 0.03235 | 0.0261458 | 19.18% | 0.0256455 | 20.72% |
| worst_regime_next_depth_change | 0.04650 | 0.0376838 | 18.96% | 0.0372697 | 19.85% |
| worst_regime_support_uncertainty | 0.03080 | 0.0251089 | 18.48% | 0.0239895 | 22.11% |

Across the 32 individual regime and block comparisons on the two seeds, margins range from 18.48% to 26.81%.

| Control | Pass | Pooled errors in block order | Regimes missed | Reward |
|---|---:|---|---:|---:|
| r0_winner | 20/39 | 0.126564 / 0.095060 / 0.131932 / 0.115631 | 4/4 | 0.0 |
| strong_competent_baseline | 29/39 | 0.037071 / 0.029893 / 0.045925 / 0.037231 | 4/4 | 0.0 |
| matched | 27/39 | 0.038355 / 0.031909 / 0.047918 / 0.033707 | 4/4 | 0.0 |
| decoupled_or_static | 27/39 | 0.093565 / 0.062569 / 0.104692 / 0.099099 | 4/4 | 0.0 |
| standalone_bypass | 3/39 | No integrated output | — | 0.0 |
| nop | 3/39 | No integrated output | — | 0.0 |

| Regime | Dev oracle | Fresh oracle | Strong baseline |
|---|---|---|---|
| forward_persistent | 0.029596 / 0.025747 / 0.037684 / 0.025109 | 0.028624 / 0.025468 / 0.036838 / 0.023947 | 0.038033 / 0.031216 / 0.047422 / 0.038242 |
| forward_reversal | 0.029390 / 0.026146 / 0.035328 / 0.023221 | 0.027652 / 0.024052 / 0.034697 / 0.023441 | 0.036722 / 0.030750 / 0.044946 / 0.037246 |
| reverse_persistent | 0.027936 / 0.023677 / 0.034774 / 0.023232 | 0.028898 / 0.025645 / 0.035877 / 0.023833 | 0.035675 / 0.027237 / 0.044779 / 0.036081 |
| reverse_reversal | 0.028927 / 0.024912 / 0.036755 / 0.024209 | 0.030228 / 0.025547 / 0.037270 / 0.023990 | 0.037852 / 0.030368 / 0.046554 / 0.037357 |

## Evidence and reproduction

Build the task environment with tag `bmebench-a-bme-234-nucleicacids-consequmi-an-error-fr:r1`. The private `trial MODE SEED NEW_DIRECTORY` script runs a clean, network-disabled, two-CPU container with all four thread limits. Use `oracle` or a control directory name as MODE. Use `frozen` or the numerical validation seed. Use `trial replay replay NEW_DIRECTORY` for the archived winner on the old task. The separate `bash r1/check` runs the scalar score cross-check. Remove only the stated image after the run.

Release evidence is in `r1/` under the four run names above, each control name with suffix `-frozen`, and `replay-replay`. Each contains results.json, reward.txt and run.log. The task manifest is `r1/frozen.sha256`. The private `r1/summary.py` checks the archive replay, repeatability, headroom, runtime and negative controls before writing this report and status. Pilot logs use provisional thresholds and are excluded from these results. The older B and C reports describe Round 0. Independent Round 1 review remains pending.
