# Round 2 engineering and validation report

## System and scope

The task remains a single CPU reconstruction job on the ARM64 compbio-gpu base. The prefetched source revision and the mapping to the two experimental aliquots are in PROVENANCE.md. I retained the upstream split barcode detector, k-mer and local alignment machinery, mapped assignment boundary and exon-count then span reducer. Both inherited hooks still execute for every scored stream. A third optional constructor argument supplies gene-specific terminal fragment starts. The per-gene fragment triples and hook signatures remain compatible with the archived submission.

A real tag can now describe the wrong insert. In the synthetic stress model a recombinant combines one molecule’s cassette with another’s insert from the same gene. Both sources have authentic observations in the panel. Pairing favors shared terminal exons with nearby alternative 3′ ends. The two parent molecules can arrive later. Even a perfect cassette sequence cannot certify the provenance of its insert. Additional high-quality UMI discrepancies originate before sequencing. Short-only keys, UMI neighbors, recurrent ends and capture dropout make exact lookup unreliable. Each gene has its own latent fragment length preference with dispersed outliers. Counts and one mapped terminal fragment start per key are the only short-aliquot measurements.

The simulator has four regimes of nineteen independent panels each, with 800 true molecules per panel. Wash progressively removes the left segment. Burst raises substitution and indel rates. Crowd concentrates expression and combines frequent endpoint coincidences with reduced capture. Reload oscillates between severe clipping and recovery under heavy unmatched fragment load. The recombinant fraction changes by batch in every regime. These are synthetic stressors. No observed specimen frequencies or clinical claims are implied.

Only one batch is sent to the worker at a time. The parent validates IDs, membership, gene, label syntax and the chosen representative before releasing the next batch. A later correction cannot erase a committed call. A recombinant placed in a true family can lower Jaccard credit and displace the representative even when it creates no phantom. Omitting plausible singletons can lower escape and phantom loss while harming spatial recovery, family membership and representative recall. The five losses apply both per regime and pooled. Each pooled limit lies below the mean of the regime ceilings.

## Reference and controls

The reference sums quality-weighted alignment paths in C++ and maintains an online partition using junction agreement, local endpoint density and cassette similarity. It estimates a fragment offset separately per gene from candidate matches available so far. It compares a shared insert and cassette origin with an independent cassette donor, including a diffuse prior for missing short-read keys. Competing candidates draw support from fragment depth, geometry and earlier observations. A singleton can be withheld even when its donor label is clear. The filter can misclassify outliers, accept a recombinant with coincident ends, or retain a mistaken early cluster. There is no seed or regime input.

* The archived winner is reconstructed by r2/recover.py from the ten source-writing commands in agent/codex.txt. r2/replay_check.py regenerates the script and the three files and compares every original case and unrounded metric to the Docker replay. See r2/replay-proof.txt. The separate install script compiles the recovered C source. The archived test replay used the unchanged Round 1 environment and tests with the requested Round 2 image tag.
* The upgraded competent control uses the previous reference likelihoods, per-gene history, splice-aware consensus and fragment recovery. It rejects singleton calls inconsistent with the full fragment length envelope including mapping jitter and handles conflicting sites using committed and same-batch support.
* The decoupled control uses all current reference computations but reconstructs each reporting interval independently. It loses prior family support and cannot accumulate the fragment calibration across batches.
* The standalone decoder aligns both directions and reconciles against short reads. It passes the smoke and is rejected for overriding fixed dispatch. The no-op runs the supplied starter.

## Verification design

The runner builds and executes the actual task with networking disabled for runs, two CPUs, four thread settings at two, 4 GiB container memory, and a 2688 MiB inference address-space cap. The 580-second deadline covers generation, inference and scoring. The outer budget is 600 seconds. Staging replaces fixed source files. The isolation and integrity checks enforce the declared programming interface under cooperative execution. No claim is made that the Python process is a security sandbox.

The smoke contains a single clean read. The private verifier uses eight structural checks, 76 scored panel checks and 25 loss checks. Seven analytic cases exercise abstention, ties, a split, a merge and contaminating both genuine and spurious families. Seven invalid membership cases exercise the parent validator. r2/scan.py checks input bounds, fragment key coverage and all limits. The audit loads the Harbor task, parses source files, compares canonical modules and scans the entire release for identifiers. PUBLIC-HANDOFF.md lists only the public digests. The complete manifest includes the solution and verifier.

## Calibration and freeze

On an initial workload of eleven panels per regime, the first validation suite (base 187319985) passed 77/77 checks. Its wash spatial margin of 11.11% was too small. I retained those results under preflight/ and made that suite calibration data. The release measures nineteen panels per regime. The parent generates the next independent panel while the isolated worker processes the current one. The worker still has access only to the current and already committed batches.

The three initial calibration bases were 8159237, 58130267 and 187319985. The add-* runs measure indices 11 through 18 for each base. calibrate.py combines them with the original eleven in order. Only the development base ships. The release manifest precedes the new random validation draw. The validation copy changes only the scored base seed. Each regime adds 1009 times its index and each panel adds 97 times its index. Independent repeats use fresh containers and compare all cases plus the digest of every scored batch’s sorted outputs.

The first 19-panel holdout, base 454309283, passed 109/109. Its wash escape margin was 27.02% and its crowd family margin was 12.73%. The original reference also took 178.49 and 176.75 seconds on the expanded suites under concurrent load. Those runs, their validation copy and their frozen tests are retained in expanded/. This suite joined calibration. The release uses the mean of all four complete 19-panel suites for each loss, divided by 0.805 for regime ceilings and 0.816 for pooled ceilings, rounded to six decimals. release_caps.py and limits.log record the final procedure. The requested margin range is checked separately on development and the subsequent fresh validation draw. It is an empirical release criterion. Margins can vary on other random draws, as the earlier calibration runs demonstrate.

Profiling showed repeated construction and scoring of short UMI candidates in the Python loop. The release moves this part into the existing native library. A lexicographically ordered list of candidate sequences is evaluated against the same copy evidence, catalogued keys and prior assignments. No decision constants changed. The verifier commitment digest allows the expanded development run to be compared to the optimized one across all 304 batch outputs.

The generated input audit covers 245,339 development reads, including 35,918 recombinants, and 246,793 validation reads, including 36,174 recombinants. Among authentic originals 15,371 and 15,334 keys respectively are absent from the fragment tables. There are 107,402 and 107,540 fragment keys outside the corresponding true long-read key sets. The stream presents 42,400 and 42,851 returning family events, counting an authentic key once per later batch containing it. See sim-scan.log for separate counts by regime.

The prior winner's pooled family loss of 0.06191 beats the 0.074474 ceiling, while its 0.85292 escape loss exceeds 0.288795. It groups authentic reads well but accepts most recombinant cassettes. The stronger geometry-aware control reduces escape to 0.37420. It still exceeds the escape ceiling in all four regimes. The independent-batch ablation keeps escape within the pooled limit at 0.26418 but loses spatial, membership and phantom credit. These differences isolate the new rejection problem from the existing need for causal state.

All runs finished with no remaining task containers. The requested build tag was removed after the release checks. See r2/cleanup.log.

## Release evidence

Development base 8159237 and fresh base 875274243 differ by a single seed substitution. Each suite contains 76 independent scored streams and 60,800 authentic originals. All three executions per suite reproduced every case and all scored batch commitments exactly. timing.sh waits for the other task containers to finish before measuring validation and development serially. Against the 580-second inner deadline these two runs give 4.16× or more runtime headroom. The host remains shared. During overlapping runs, the slowest reference time was 162.449 seconds, corresponding to 3.57× against the inner deadline and 3.69× against the outer deadline. Both the serial and concurrent timings are retained. Headroom on each continuous limit is 100 × (limit − loss) / limit. The control failures are measured on development panels.

| Docker run | Reward | Passed | Seconds | Peak worker MiB | Margin range or failed regimes |
|---|---:|---:|---:|---:|---|
| dev | 1.0 | 109/109 | 135.040 | 42.53 | 16.63–20.30% |
| dev2 | 1.0 | 109/109 | 162.449 | 42.43 | 16.63–20.30% |
| unseen | 1.0 | 109/109 | 133.420 | 43.23 | 15.34–23.92% |
| unseen2 | 1.0 | 109/109 | 145.803 | 43.38 | 15.34–23.92% |
| dev_solo | 1.0 | 109/109 | 108.311 | 42.45 | 16.63–20.30% |
| unseen_solo | 1.0 | 109/109 | 139.413 | 43.23 | 15.34–23.92% |
| r1_winner | 0.0 | 89/109 | 477.212 | 147.86 | wash, burst, crowd, reload (20/25 loss checks failed) |
| strong_competent_baseline | 0.0 | 89/109 | 212.099 | 42.9 | wash, burst, crowd, reload (20/25 loss checks failed) |
| decoupled_or_static | 0.0 | 97/109 | 200.977 | 38.56 | wash, burst, crowd, reload (12/25 loss checks failed) |
| standalone_bypass | 0.0 | 0/26 | 0.180 | 0.0 | fixed dispatch override |
| nop | 0.0 | 94/109 | 91.565 | 35.89 | wash, burst, crowd, reload (15/25 loss checks failed) |

### Pooled losses

| Run | Spatial | Family | Phantom | Lost rep | Escape |
|---|---:|---:|---:|---:|---:|
| dev | 0.040845 | 0.061260 | 0.160082 | 0.113865 | 0.239625 |
| unseen | 0.041119 | 0.061436 | 0.158355 | 0.109786 | 0.238402 |
| r1_winner | 0.093903 | 0.061911 | 0.581497 | 0.227697 | 0.852918 |
| strong_competent_baseline | 0.059121 | 0.072152 | 0.197747 | 0.157829 | 0.374204 |
| decoupled_or_static | 0.051028 | 0.082163 | 0.206217 | 0.126694 | 0.264180 |
| nop | 1.000000 | 1.000000 | 0.000000 | 1.000000 | 0.000000 |

The archived winner earned 1.0 on all 79 prior checks. On the new task it completed the same fixed interface and all 76 panel checks. Its rejection behavior is measured on the recombinant denominator even for a perfectly recovered donor. The upgraded control also completed every panel and failed each of the four regimes. Neither result depends on a timeout or missing input field.

### All reference limits

| Scope | Loss | Ceiling | Development | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| wash | Spatial | 0.041292 | 0.033203 | 19.59% | 0.034958 | 15.34% |
| wash | Family | 0.050731 | 0.040541 | 20.09% | 0.042501 | 16.22% |
| wash | Phantom | 0.153890 | 0.125000 | 18.77% | 0.123618 | 19.67% |
| wash | Lost rep | 0.111781 | 0.092697 | 17.07% | 0.091645 | 18.01% |
| wash | Escape | 0.242333 | 0.196227 | 19.03% | 0.202644 | 16.38% |
| burst | Spatial | 0.049437 | 0.040654 | 17.77% | 0.038236 | 22.66% |
| burst | Family | 0.080865 | 0.066124 | 18.23% | 0.062774 | 22.37% |
| burst | Phantom | 0.186274 | 0.152039 | 18.38% | 0.148224 | 20.43% |
| burst | Lost rep | 0.129025 | 0.105789 | 18.01% | 0.098158 | 23.92% |
| burst | Escape | 0.270502 | 0.219542 | 18.84% | 0.211770 | 21.71% |
| crowd | Spatial | 0.056416 | 0.044961 | 20.30% | 0.045494 | 19.36% |
| crowd | Family | 0.098453 | 0.079725 | 19.02% | 0.081733 | 16.98% |
| crowd | Phantom | 0.246057 | 0.200658 | 18.45% | 0.196711 | 20.05% |
| crowd | Lost rep | 0.175956 | 0.143684 | 18.34% | 0.140000 | 20.43% |
| crowd | Escape | 0.364335 | 0.301462 | 17.26% | 0.296563 | 18.60% |
| reload | Spatial | 0.054879 | 0.044560 | 18.80% | 0.045788 | 16.57% |
| reload | Family | 0.071918 | 0.058648 | 18.45% | 0.058738 | 18.33% |
| reload | Phantom | 0.197225 | 0.162632 | 17.54% | 0.164868 | 16.41% |
| reload | Lost rep | 0.137014 | 0.113289 | 17.32% | 0.109342 | 20.20% |
| reload | Escape | 0.293798 | 0.241269 | 17.88% | 0.242632 | 17.42% |
| pooled | Spatial | 0.049825 | 0.040845 | 18.02% | 0.041119 | 17.47% |
| pooled | Family | 0.074474 | 0.061260 | 17.74% | 0.061436 | 17.51% |
| pooled | Phantom | 0.193221 | 0.160082 | 17.15% | 0.158355 | 18.04% |
| pooled | Lost rep | 0.136578 | 0.113865 | 16.63% | 0.109786 | 19.62% |
| pooled | Escape | 0.288795 | 0.239625 | 17.03% | 0.238402 | 17.45% |

### Reproduction

Run scripts from the private r2 directory. Use build.sh, then run.sh with the control name or oracle and a new output directory name. A third argument of "$PWD/validation/tests" selects the validation suite. Every output directory contains the log, reward and case-level results. scan.sh audits both generated suites. replay_check.py verifies the historical reconstruction. report.py checks the manifests, validation delta, repeatability, margins and controls. Do not use calibration scripts for verification, as they rewrite task limits.

The complete task manifest is r2/freeze.sha256. Its SHA-256 is `7e0433c9775441d5509f0bf796281e008a3dc6ece1491077f8154adebacba8a1`.

The dev commitment digest is `e73203a7921a3b2785f33a24fad8c4030d95239deec1d6a9e1ea63abef2d3ec7`.

The unseen commitment digest is `d74f38bcce8598a761a65eaf5816be0a11b92ae5549e537b0b0d3d612e2cc168`.
