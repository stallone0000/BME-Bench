# Role A repair and verification

## Scope and source

The task starts with mappability-adjusted expected depth, observed depth and locally phased allelic pileups. Each synthetic autosome has 1,280 bins of 50 kb and 144 cells in 18 lineages. A full suite contains 36 panels, or 6,635,520 cell-bins. The read-only upstream revision, full-text crosswalk, preprint distinction and source notice are in PROVENANCE.md and THIRD-PARTY-NOTICE. The computation uses CPU only. It evaluates synthetic inference and makes no claim about patient outcomes.

The upstream prep_input_table computes total, folded fraction, read counts and depth ratio. The new front end consumes those columns. The upstream pairsum constructs the seven dosage candidates. Batched infer_ploidy normalizes evidence over all dosage and suppression hypotheses. The second stage infers the copy-number path and merge_adjacent_bins exports maximal runs. The verifier checks protected source hashes, loads only those three modules, interleaves evidence calls and challenges the segmentation function independently. The standalone control runs its own smoke successfully outside those modules and earns zero in the unchanged workspace.

## What changed

* A two-way robust fit uses approximately balanced, depth-consistent observations to anchor library and locus offsets. The variance contains estimated offset uncertainty. A Laplace approximation integrates over log-scale amplification in the Poisson likelihood. Orientation-marginalized beta-binomial evidence handles either phase and vanishes for absent reads.
* The latent process has one neutral state and three duration states per alteration, crossed with three amplification states. Each panel gets three forward and backward updates. Counts of starts estimate event intensity and the distribution of dosage pairs. Mature occupancy estimates tract duration beyond the two compulsory initial bins. Expected amplification transitions estimate dropout entry and recovery. Both chromosome ends permit events, while only mature events can reach the final bin.
* Relatives provide leave-one-out state and boundary support. An extra short-tract proposal pass recovers shared signals too weak to make a private call. Its output affects peer support only. The per-tract contribution to emission odds is bounded, so support cannot compound indefinitely with length. A final joint pass and constrained posterior-risk decoder select legal runs without a positive altered-state offset.
* The independent generator, default seeds, original 89 checks, matching and counting rules are unchanged. The verifier records a SHA-256 digest of decoded prediction matrices in panel order to check repeatability. All ten numerical limits were tightened together in the contract and scorer. The contract also specifies interface probes and clarifies the regime aggregation and missing observations.

## Independent checks

An explicit enumeration of 44,469 joint paths on a six-bin chromosome reproduced the dosage and entry posteriors and dropout transition counts with maximum absolute discrepancy below 5e-15. A separate set-based audit passed 447 metric comparisons and rejected two illegal partitions. See repair/check_smoother.py, repair/audit_metrics.py and their logs. Structural, isolation and determinism checks are binary and allow zero failures.

The 12 graded regimes cover mixed lengths, prolonged dropout, shared locus waves, depth-ambiguous dosages, focal and terminal events, sparse coverage, heterogeneous scatter, allelic deserts, assignment error, subclonal conflict, library and burden shifts, and combined stress. Private and shared misses, false discoveries, altered-bin errors and breakpoint symmetric differences are ratios of summed counts. Each regime has a separate ceiling on every error. The published pooled limits and the largest rate for each common regime ceiling are the binding comparisons. All margins below use 100 × (1 − error / limit).
