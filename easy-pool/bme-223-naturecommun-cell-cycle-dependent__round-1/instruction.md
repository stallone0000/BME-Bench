# Reconstruct three generations of chromosome instability

A repaired parent genome is available as an oriented interval graph. One daughter continues the lineage at each of three divisions. Broken arms can fold back repeatedly, and acentric products can disappear permanently. A paired assay at the first division and two later libraries with uncertain sample order probe different branches of this lineage.

Implement `infer` in `/workspace/genome.cpp` using the supplied C++ genome engine. Return calibrated probabilities for each derivative's complete inheritance history and each chromosome's pair of assay phases. The same history must account for all copies on both homologs and across all three divisions.

Read `/workspace/CONTRACT.md` for the physical model, interface, limits and acceptance criteria. Run `python3 smoke.py` for a build and output shape check.
