# Role A engineering report, Round 1

## What changed

One reconstruction task retains the two inherited hooks, split 8+6 tag layout, k-mer and local-alignment front end, gene-local mapped exon blocks and the exon-count/span representative reducer. PROVENANCE.md records the source revision and the two experimental aliquots. The sequencing simulator and the reporting schedule are synthetic. There are no patient sequences, clinical endpoints or claims of biological validation.

A short-read fragment table from the same library now includes unmatched molecules, missing keys and low-count UMI errors. Each of the 36 scored tissue panels contains 1,200 original molecules. Copies are shuffled across four reporting intervals. Suffix-sharing tags and one-base neighbors compete under changes in prefix loss. Different molecules may share junctions, endpoints and UMIs. The six stresses are progressive left clipping, high base error, sparse short coverage, concentrated expression, severe 5′ truncation and a nonmonotonic clipping schedule with high short-only load.

The parent sends just one batch at a time to the isolated worker. A complete local decision must come back before the next request. The parent retains serialized results and disallows past, future, duplicated or cross-gene read IDs. No labels or per-batch feedback reach the worker. For each gene and reported key the best of the local winners is the global representative under the same total ordering. A bad early key can cause an extra family, displace a representative, or permanently split a true family. Omission reduces opportunities for phantom calls but loses spatial, identity and membership credit. A single family can have good membership and a consistently wrong key.

The reference compiles a CPU C++17 library. It marginalizes quality-weighted alignments over split-tag and UMI boundaries, then uses tag likelihood overlap, splice agreement, local end density and approximate UMI distance to maintain a latent family partition. The filter rescores alternative keys using the fragment table, archived raw evidence and previous calls. Only newly arrived reads receive those calls. The search is approximate. An early linkage error can persist and candidate neighborhoods can miss the true sequence. No regime, seed or scoring module is used for inference.

## Controls

* The exact prior submission was recovered from the recorded command sequence, including the last density adjustment. r1/replay_check.py compares all three reconstructed sources and all archived numerical cases to the Docker replay. Source sizes also match the recorded final directory listing. The archived replay earned 1.0 on 24/24 checks. Its unmodified hooks accept Round 1 input and complete all six regimes.
* The competent baseline shares the C++ likelihood library. It incorporates fragment candidates, quality, splice and endpoint evidence, ranks reads within a batch and caches committed calls across batches. It scores each new read separately. A high-confidence wrong call can become support for subsequent observations.
* The static ablation keeps the full reference alignment, fragment library and within-batch consensus. It starts an empty family history each batch.
* The independent local-alignment decoder calls both orientations and reconciles with nearby fragment UMIs. It passes smoke but overrides the fixed detector dispatch, so the structural check rejects it. The no-op is the unchanged starter.

## Calibration and isolation

The development base is 4187110. Base 16318627 supplied additional calibration. The first holdout, 479400972, passed the initial 35 limits, but two lost-representative margins were 12.70% and 28.54%. It is included in calibration and preserved under r1/preflight/. No panels were dropped. r1/stable_caps.py computes limits from the three complete suites. The solver and observation model were unchanged. The executable and scoring manifest was written before drawing a new validation base of SEED. Validation differs in that single integer only. Each regime adds 100 times its zero-based index and each panel adds its zero-based index. Only the development base ships in the task.

A fresh Docker container uses the specified ARM64 base, network disabled, two CPUs, 4 GiB and four thread caps set to two. The worker's address-space limit is 2688 MiB. Fixed copies supplant editable copies in staging. The structural probes include a missing gene between batches and replay on new streams. The public smoke is one read and allows abstention. Analytic checks cover equal-rank ties, higher exon count over longer span, split, merge, omission, malformed keys, reuse and out-of-interval calls. The audit compares public and fixed sources, parses the Harbor task and scans the shipped files for identifying text.

The release scan found 185,266 development and 185,017 validation long reads. Respectively 16,262 and 15,920 true keys were absent from the fragment tables. The tables contained 82,328 and 82,326 keys absent from the long reads. Repeated appearances of previously seen true keys in a later batch numbered 75,438 and 74,919, counting a key once per returning batch. These totals are recorded by regime in sim-scan.log.

The two Round 1 evaluations of the archived winner both failed all six regimes. Its aggregate losses varied slightly between processes, by at most 0.000024. The sources were retained without modifying its implementation. The reference solution has its own determinism check below. After drawing the validation seed I removed one duplicated sentence from CONTRACT.md and rebuilt the image. The before and after manifests differ only on that file. No thresholds, executable code or observations changed.

The archived solver and the static ablation each failed all 35 quantitative comparisons. The static comparison uses the release oracle with a fresh cache per batch. Its spatial loss increased from 0.05434 to 0.11234 and its phantom loss from 0.24984 to 0.53736. This measures the contribution of state under the same fragment table, alignment and decision rules.

The competent baseline met the pooled family limit at 0.10250. Its pooled identity loss was 0.18729, well above 0.11103. In all six regimes it failed at least one limit. Its comparatively good family score illustrates why the same reads need to be evaluated for both grouping and biological identity.
