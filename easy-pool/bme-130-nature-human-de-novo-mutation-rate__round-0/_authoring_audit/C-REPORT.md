# Role C independent audit — bme-130-nature-human-de-novo-mutation-rate

**Ready for Luna · 96/100 · Round 0 repair · No outstanding defects**

## 1. Publication and executable grounding

- The seed identifies the 2025 Nature article by Porubsky et al., DOI 10.1038/s41586-025-08922-2. Both paper links resolve. pdfinfo parsed 31 pages, and the 162,917-character text gives 23 April 2025 as publication date. Both SHA-256 digests match PROVENANCE.md. The previous preprint finding is resolved.
- Methods lines 2194–2196 link the repository matching the checkout origin. The clean checkout HEAD equals seed e12aca6b49ee7208952467db4a2a9e2f79b98efb. PROVENANCE.md maps recombination inference (2177–2203) to code/inheritance_vectors/viterbi.py and TR concordance (2467–2479) to pipelines/tandem-repeats/helpers/consistency.py. Lines 2540–2547 support the trio coverage cutoff and haplotype denominator.
- Compared source directly. The installed powerset and convert_state match upstream, and create_transition_matrix retains the symmetric-difference weighting. The repeat operator vectorizes both diploid assignments for pure repeats. panel.run invokes both modules. The oracle uses membership vectors, transition distances, phased markers and allele residuals in joint sibling inference. This is substantive pedigree bioinformatics on simulated measurements. It does not reproduce the entire sequencing study.
- The task requires chromosome-wide probability estimates with dependent siblings, assay errors and ambiguous transmission. The public model and smoke check leave inference design open. There is no exact-output fixture, optimization certificate or generic fitted classifier.

## 2. Anonymity and execution

- Inspected instruction.md and all environment files. No paper identifiers, author credits, venue or repository links appear. No task-root README exists. The whole task tree returned zero matches for the specified local identities, host, group, shared path and mirrors. task.toml names BME-Bench and has no verifier environment override.
- Dockerfile uses bmebench-base-compbio-gpu:arm64. Local image inspection confirmed arm64 and default root. The seed and task specify CPU execution and zero GPUs, so no GPU compose file is needed. The 4096 MiB container allocation includes verifier overhead. The grader independently limits worker RSS to 3 GiB. Oracle peak was 75,484 KiB with no VRAM use.
- Fixed per-panel RNG seeds, single-thread numerical settings and local dependencies support deterministic offline execution. solve.sh appends only the two solution bodies and never reads tests. test.sh protects the test directory and launches the grader. The unprivileged worker receives observations while the grader retains truth.
- CONTRACT.md now states the 580-second deadline from before staging, polling interval and outer 600-second timeout. No timing-based quality metric applies.

## 3. Native receipts and controls

Inspected the two synth/b-verify-jobs task directories, including Harbor 0.28.0 locks, trial results, reward files, verifier results and nop traceback. Both trials have null exception_info and valid rewards. All five current test hashes match B's freeze manifest. No Harbor rerun.

| Trial suffix | Reward | Passed | Evidence |
|---|---:|---:|---|
| oracle eadmy5Q | 1.0 | 85/85 | 72 chromosome totals, 12 regime gates and pooled gate in 6.643 grader seconds |
| nop xHMaXWS | 0.0 | 0/85 | Starter measure raises NotImplementedError on first input |

Nop lists all 85 failures because grade.py initializes the full suite before running the worker. It generated the batch and stopped on the starter exception. Only the oracle receipt demonstrates complete numerical execution. This is consistent with the verifier's failure handling.

- Recomputed all 78 oracle losses from individual numerator and denominator pairs. The smallest margin was 18.35% of the ceiling, pooled rate 0.00440889925 against 0.00540. The independent joint control also passed 85/85.
- Checked B's control logs and source. Standalone bypass earned 0.0 on protected driver replacement. Prefix checks and runtime tracing require the supplied pipeline to execute. Tracing alone cannot establish how each intermediate influenced an arbitrary submission.
- The two-pass four-state smoother integrates sibling evidence over 48 shared configurations. It passed all 72 structural checks but earned 0.0. Recomputed inheritance/crossover losses were 0.027169/0.016893 in phase, 0.003515/0.005194 in hotspots and 0.003778/0.006845 in blackout, all above 0.00290/0.00515. Pooled gates also failed. Static earned 0.0. Round 0 has no previous winner.

## 4. Fairness and direct checks

Compared cohort.py, worker.py, grade.py and metrics.py with the public integration rules, array dimensions, homolog coding, bp and motif-copy units, shared errors, class ordering, callable mask, output invariants and all six pooled and per-regime limits. No undisclosed scoring requirement found. Ran a small independent metrics fixture offline in the ARM64 base image.

1. For adjacent origin probabilities 0.25 and 0.75, the boundary switch probability 0.5 passed. Lowering it by 2e-7 failed as required by the 1e-7 tolerance.
2. A 0.5 tie between classes 1 and 2 selected class 1. A second nonzero call at exactly 0.5 counted. One hit among two calls and two true valid events gave false discovery and miss of 1/2 each.
3. Motifs of 2, 3 and 7 bp contributed absolute count errors of 0, 1 and 0.5. An invalid fourth pair was excluded. The grader returned 1.5/6, preserving group boundaries and two haplotypes per valid pair.
