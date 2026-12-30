# Reconcile chromosome inheritance with pooled copy counts

A damaged chromosome can fuse to its sister and rupture again in a later generation. The new end may heal if the rupture hits an earlier fold. A separate assay counts groups of markers exactly, but the counts and the noisy dosage libraries share an uncertain sample order. Two groups can probe different sites on one rearranged arm.

Implement `infer` in `/workspace/genome.cpp` using the supplied C++17 genome engine. Return probabilities for complete inheritance histories and phase pairs. The same probabilities must explain both assays and conserve the observed marker counts.

Read `/workspace/CONTRACT.md` for the model, interface, limits and all acceptance criteria. Run `python3 smoke.py` for a build and output shape check.
