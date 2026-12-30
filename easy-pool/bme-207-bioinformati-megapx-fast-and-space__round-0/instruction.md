# Rebuild the peptide screening engine

A proteomics facility screens batches of short de novo peptides against related protein collections. Its existing implementation treats every collection as a separate physical bin. Shared sequence, uncertain residue calls and ragged protein lengths make this too expensive. The facility needs a compact index that can still account for every hit in every collection.

Complete the C++ engine in `/workspace/src/mutate.cpp` and `/workspace/src/hibf_util.cpp`. Implement the specified reference expansion, construct a lossless physical layout, run the approximate screen, confirm assignments and return both sets of totals. Your design must work within simultaneous build, storage, read, collision, peak capacity and update budgets.

Read `/workspace/CONTRACT.md` for the complete interface, workload envelope, scoring and constraints. The supplied driver and kernel are part of the system. Only the two named source files are submitted. Run `make` and `./smoke.sh` in `/workspace` for a build and binary framing check. The starter passes this check with incomplete results.
