# Source record

Bertil Schmidt, Felix Kallenborn, Alexander Wichmann, Alejandro Chacon and Christian Hundt. “gpuPairHMM: High-speed Pair-HMM Forward Algorithm for DNA Variant Calling on GPUs.” IEEE/ACM TCBB (2026, seed citation), DOI 10.1109/tcbbio.2026.3657252. The supplied full text is the earlier preprint arXiv:2411.11547v1 (18 Nov 2024), https://arxiv.org/pdf/2411.11547v1.pdf. Section and line references here refer to that text and the pinned tree, not an assumed identical journal revision.

Official source https://github.com/asbschmidt/gpupairhmm at 3965d2d3313682532ebb53cceec4876cb4da7b24 (git rev-parse HEAD verified). Read-only links paper.pdf, paper.txt and upstream-repo resolve to seed paths. Apache 2.0 license retained. No upstream NOTICE or source-level attribution headers on the extracts.

| Full text | Pinned source and use |
|---|---|
| II.A Fig 1, Eqs 1–3, free starts, terminal sum | `pairhmm_kernels.cuh:1828–2152` `Coefficients`, `PairHMMState`, `2570–2624` initialization and border exchange. Adapted to multi-tile bidirectional extended-exponent updates carrying `(p, open, ext, ext2, exp)`. `D(0,0)` follows the top row; unit starts divide by full length at `combine`. |
| II.A Eq 4, III.B five-letter emission & multi-tile loop | `utility_kernels.cuh:convert_DNA`, `pairhmm_kernels.cuh:2154–2624` `LambdaArray`, `construct_PSSM_warp_coalesced(tileNr)`, and `PairHMM_float_multitile_kernel` multi-tile loop. Round 1 activates true 1-tile and 2-tile (`m ≤ 256`) execution with an explicit inter-tile device seam buffer (`Border* seam`) in both forward and reversed-tile backward sweeps. |
| II.B, III.A–B Fig 2 | `pairhmm_kernels.cuh:1818–1826,2167ff,2602–2624,2810ff` `group_reduce_broadcast`, local state, synchronous warp shuffles, sequence propagation. Used in multi-tile fragment kernels and extended-exponent warp-reduced `combine`. |
| III.A, III.C Fig 3 | `tuningconfigs.hpp:5–24` `AlignmentThreadLayout` and `PairHMMKernelConfig`, `gpuworker.cuh:654–948` chunked/partitioned GPU execution. Adapted to causal multi-epoch streaming with a fixed-capacity persistent GPU boundary cache (`copy_cache_boundaries`) and 4-warp block miss scheduling. |
| IV.A–C Eq 5, Fig 4, Tables I–II | `benchmark_peakperformance.cu` and `gpuworker.cuh`. Paper benchmarks variable read lengths up to 247 bp (10s) and haplotype lengths up to 521 bp (NA12878) using useful-cell throughput. Round 1 covers read lengths 1–256 bp and haplotype lengths 2–512 bp with deterministic GPU miss-work, materialization, churn, skew, and block-idle budgets. |

## Round 1 Hardening Extensions

Round 1 escalates Round 0 structurally along two orthogonal real-BME-systems dimensions:

1. **Multi-Tile Extended-Exponent Second-Order Pair-HMM Physics**: Extends reads to `1 ≤ m ≤ 256` across `1–2` GPU wavefront tiles with explicit inter-tile device seam exchange (`tileNr = 0, 1` forward; `1, 0` backward), integer base-2 exponent tracking (`Weight { p, o, e, e2, exp }`) preventing binary64 underflow at `Z < 10^-410`, and four coupled variant-calling observables (`log10p`, `mean_open`, `mean_ext`, `var_ext`).
2. **Causal Multi-Epoch Streaming with Bounded Persistent GPU Boundary Cache**: Replaces isolated static panels with 7-epoch causal active-region streams sharing a fixed read pileup and a physically enforced bounded GPU boundary cache (`|Cache| ≤ K_cap` via `copy_cache_boundaries`). Adds abrupt haplotype family turnover, transient degree-1 chimeras and degree-2 noise bursts, brief family dormancy/re-entry, inter-epoch allele multiplicity drift, and subclonal expansion under six tightly balanced dual-lock Pareto axes (`L, R, M, S, W, C`).

These multi-epoch streaming rules, extended-exponent second-order moments, synthetic regimes, and six normalized ceilings are benchmark extensions for computational evaluation, with no patient data or clinical validation implied.

## Round 2 additions

Rechecked the pinned tree and license. The residual-letter schedule uses the four-warp grouping around the existing coalesced position-specific emission layout. The changes add exact state transfer from a device cache to the two directional sweeps. Physical execution truncates the sequence buffer before launch. The original read tiling, shuffles and lane ownership remain in use. The extension preserves full likelihood and moment semantics, including all paths wholly inside a cached region. The restart protocol, workloads and service targets are benchmark extensions. The hidden data are generated sequencing scenarios, with no patient-level or clinical-performance claims.
