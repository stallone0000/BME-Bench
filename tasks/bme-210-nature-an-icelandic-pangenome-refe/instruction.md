# Resolve paired reads in duplicated genomic regions

A capture assay covers several nearly identical loci in two parents and their child. Some phased sequences occur at more than one locus. Misplacing fragments can hide a less common allele or suggest a spurious transmission.

Extend the C++ mapper in `/workspace`. Implement the paired sequence scoring stage in `src/sequence_utils.cpp` and the family inference stage in `src/alignment_utils.cpp`. Return origin probabilities for every fragment and copy probabilities for each parent's transmitted and untransmitted haplotypes. The fixed mapper provides the panel anchors and handles sequence orientation, batching and serialization.

Read `CONTRACT.md` for the sampling model, source boundaries, probability conventions and all acceptance limits. The task is deterministic, offline and CPU-only. Run `make smoke` to check the interface. The tiny example has no accuracy check. The verifier rebuilds from source and evaluates both pooled errors and worst-case performance across twelve hidden capture regimes.
