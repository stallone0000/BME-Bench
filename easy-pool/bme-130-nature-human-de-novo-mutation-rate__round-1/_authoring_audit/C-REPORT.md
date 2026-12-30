# Role C independent audit · Round 1

**ready_for_luna · 97/100 · no blocking defects**

Task `bme-130-nature-human-de-novo-mutation-rate` passed the grounding, anonymity, engineering, fairness and control gates. The score reflects strong direct evidence, with limited assurance about how arbitrary submissions use intermediate values.

## 1. Paper and official implementation

- Seed year 2025 matches the PDF's online date of 23 April 2025 and DOI 10.1038/s41586-025-08922-2. All three authoring symlinks resolve. The 31-page publisher PDF parsed successfully. Fresh pdftotext output matched all 162,917 characters of paper.txt byte for byte. Both SHA-256 digests match PROVENANCE.md.
- Methods lines 2192–2196 identify the Platinum Pedigree Consortium inheritance repository. The checkout has a clean working tree, matching origin and exact seed HEAD `e12aca6b49ee7208952467db4a2a9e2f79b98efb`.
- PROVENANCE.md connects Methods 2177–2203 to code/inheritance_vectors/viterbi.py. The supplied powerset and convert_state match the upstream syntax trees. The transition function keeps the executable logic, omitting the placeholder docstring and comments. With stay 1 and punishment 0.5, negative log base two recovers the number of sibling changes. The oracle uses those counts, subset bits and converted markers for transitions, phase correction and posterior inference.
- Methods 2467–2479 map to pipelines/tandem-repeats/helpers/consistency.py. The vectorized eval_assignment keeps both diploid residual orderings for the likelihood. Methods 2540–2547 support the trio depth mask and per-haplotype denominator. The simulation and probabilistic observation model are documented extensions.

## 2. Anonymity and execution

- Reviewed instruction.md and the entire environment including license and smoke input. No root README exists. No paper title, byline, venue, publication identifier or repository link leaked. The full task tree was clean for the specified usernames, hostname, group, private path and mirrors. task.toml names BME-Bench and has no verifier.environment section.
- Docker inspection confirmed arm64 and default root for bmebench-base-compbio-gpu:arm64. The seed and manifest specify CPU execution, two CPUs and zero GPUs. No GPU compose file is needed. The verifier drops worker privileges. Deterministic seeded chromosome generation and single-threaded numerical computation require no downloads.
- Harbor allocates 4096 MiB. To check actual usage, I ran the supplied solution and verifier directly in Docker with networking disabled, two CPUs and memory plus swap capped at 3 GiB. All 745 checks passed with the same displayed losses, 267,829,248 bytes cgroup peak, 174,004 KiB worker peak and zero VRAM. Harbor was not rerun.
- solve.sh installs only the two solution fragments below the edit boundaries. Neither fragment reads tests or labels. The pipeline integrates family transmission, phase uncertainty, offspring linkage, repeat sizing, dropout and read support. The worker stream transports arrays internally. Success requires calibrated inference on unseen chromosomes. The public law leaves the inference algorithm open.

## 3. Native Harbor evidence

Both job locks under `synth/b-verify-jobs/bme-130-nature-human-de-novo-mutation-rate-{oracle,nop}` identify Harbor 0.28.0. Both trial result.json files have null exception_info, valid rewards and matching task checksum `145d602266d774d41cc1805ebc6eb40479378f348e55bb628b1298101c70f7fd`. All five current test files match b-controls/final.sha256.

| Trial suffix | verifier/reward.txt | verifier/results.json and stdout |
|---|---:|---|
| 6DsYYnU | 1.0 | Worker exit 0. All 720 panels across eight stresses of 90 and all 25 loss gates passed. |
| y3JzABi | 0.0 | Worker exit 1 at the starter measure function. All 745 entries recorded failed. |

Nop generated the inputs and stopped on the first unimplemented call. Its 745 entries are fail-closed accounting. Only the oracle completed full scoring in the native pair. This behavior matches the published incomplete-run rule.

## 4. Fairness and direct scorer checks

Compared generate.py, grade.py, worker.py, panel.py and score.py with the instructions and contract. Side and phase conventions, bp versus motif copies, missing values, shared effects, depth mask, output shapes, probability bounds, invalid-row sentinel, file and worker limits, five denominators and all 25 inclusive ceilings agree. Minimum relative headroom across saved unrounded oracle values was 17.58% for Gaps rate (0.016237018426382737 against 0.0197). Native worker elapsed time was 25.64 s within 580 s, with a 600 s outer timeout. No speed metric affects reward.

I exercised score.py directly with two valid rows and one child.

1. Origin probabilities 0.2 and 0.7 with change 0.7 give joint probabilities (0.2, 0.6, 0.1, 0.1). For true 01 the squared loss is 0.22 and crossover error is 0.09, both observed. Change 0.499999 was rejected below the tolerated lower bound.
2. A 0.5 tie between classes 1 and 2 with truth 2 selected class 1, costing two errors. A second 0.5 positive against truth 0 raised the observed total to three.
3. Motifs 2 and 3 bp with opposite event-mass errors of 0.5 contributed 0.0625 each. The observed rate numerator was 0.125, preserving the band boundary and factor of four.

## 5. Control evidence

Reviewed b-controls/blind scripts, logs and result files. Driver and prefix hashes plus per-panel operator guards enforce integration. The standalone driver replacement scored 0.0 on panel integrity. Execution guards cannot establish semantic dependence for every possible submission. The reference implementation directly consumes both upstream-derived stages.

| Control | Completed panels | Failed gates in Assembly, Gaps, Stutter, Overlap, Pooled | Reward |
|---|---:|---|---:|
| Static | 720 | 5, 5, 5, 5, 5 | 0.0 |
| Competent smoother | 720 | 4, 2, 4, 4, 4 | 0.0 |
| Round 0 winner | 720 | 4, 5, 4, 4, 4 | 0.0 |

The competent control uses eight-state per-child forward-backward smoothing, phase bridges, assay orderings, dropout, shared-bias marginalization, spanning reads and local offspring evidence. Its approximation misses joint sibling and repeat feedback. Both recovered winner module hashes match r1/recovered.log. Both substantive controls failed each cohort on quantitative performance with valid outputs.
