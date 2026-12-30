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
