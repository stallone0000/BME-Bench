# Resolve serial single-cell capture reads in duplicated genomic regions

A family sequencing assay targets several nearly identical loci in two parents and their child. Each pulse consumes a fresh physical copy from a finite single-cell library. The molecule active at the end of one pulse may persist into the next. Read pairs, capture efficiencies and inheritance all constrain which copy was active.

Extend the C++ mapper in `/workspace`. Implement paired sequence scoring in `src/sequence_utils.cpp` and family inference in `src/alignment_utils.cpp`. Report a distribution over source paths for each pair and over transmitted and remaining haplotypes for each parent at each locus. The fixed mapper provides panel anchors, oriented reads and pulse calibrations.

Read `CONTRACT.md` for the assay model, source boundaries, output invariants, resource budgets and accuracy limits. The task is deterministic, offline and CPU-only. Run `make smoke` for a three-fragment interface check. The verifier rebuilds from source and checks six errors both within each of six hidden regimes and across the pooled observations.
