A variant caller scores many reads against a panel of related candidate haplotypes. Its CUDA engine can reuse identical fragments, but the current split policy wastes work and the device state updates are incomplete. Recover the likelihood and the expected number of gap extensions for every read and candidate. Preserve the fragment boundaries so downstream stages can reuse them.

Work in `/workspace`. Implement the marked sections of `tuningconfigs.hpp` and `pairhmm_kernels.cuh`. Your cut plan determines which directional jobs actually run on the GPU. You must satisfy the numerical checks, keep work and storage low, and limit length imbalance both within each pair and across warps sharing a block.

Read `CONTRACT.md` for the model, interfaces and all grading rules. Run `make smoke` for a build and interface check. It provides no correctness or performance verdict. The verifier rebuilds the supplied driver with your changes and evaluates hidden panels offline.
