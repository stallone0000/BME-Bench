A variant caller repeatedly scores a fixed read pileup as candidate haplotypes change in an active region. Its CUDA engine can reuse exact fragment boundaries and resume a longer job from a shorter boundary held in device memory. The starter discards the cache and leaves the device updates incomplete.

Work in `/workspace`. Implement the marked regions of `tuningconfigs.hpp` and `pairhmm_kernels.cuh`. Return the log-likelihood, expected gap openings, expected gap extensions and gap-extension variance for every read and candidate. Every computed boundary must remain valid for later joins and restarts, including across tile seams and at probabilities below binary64 range.

Plan each epoch before the next panel arrives. Choose cuts, execution mode and retention within the physical cache capacity. Both directional work budgets, materialization, cut imbalance, wavefront overhead and admissions are graded separately for every regime and across the pooled workload.

Read `CONTRACT.md` for the model, interfaces and grading rules. Run `make smoke` for a build and framing check. The verifier rebuilds the driver from source and evaluates hidden streams offline.
