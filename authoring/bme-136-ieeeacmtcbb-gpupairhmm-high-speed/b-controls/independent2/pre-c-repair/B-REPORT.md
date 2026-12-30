# Role B independent verification

All public digests matched the handoff. The public files contain no paper or local infrastructure identifiers. The only license links refer to Apache. The authorized compbio GPU image inherits root. The public driver uses real sequence conversion, shared emissions, warp shuffles, directional CUDA sweeps and the GPU join. The contract specifies seam ownership, ties, padding and exact aggregate denominators.

I moved the previous verifier aside unread and froze the replacement before inspecting the solution. The manifest and replay scripts are in `b-controls/independent2`. Run `harbor.sh` and `run.sh` from the repository root. The latter builds the manual image used by `precision.sh`. Native logs are under `synth/b-verify-jobs` with the task ID followed by -oracle or -nop.

## Hidden checks

Seed 308931 + 173k + p selects each regime k and panel p in zero-based order. Three recombinant groups per panel have shared junctions, shifted arm lengths and repeated candidates. Regimes cover warp edges, short reads, ambiguity, homopolymers, low quality, insertion and deletion bursts, high-confidence discordance, tandem repeats, alternating extremes, sparse N and near-maximum reads. Panels include two-base and 512-base candidates, up to eight reads and 160 haplotypes.

The CPU reference sums forward paths, scatters backward continuation weights with vertical closure before crossing the seam, and independently evaluates every unsplit candidate. Each panel has three mandatory checks covering both directional records and the complete answers. Five exact work ratios apply to each regime and the pool. All 245 checks must pass. Inputs stay valid. Separate framing tests rejected negative and end cuts, short and extra bytes, and NaN records.

The grader hashes the immutable source around editable regions, stages only the five files, rebuilds with nvcc and checks the device run and exact binary framing. The bypass compiled and ran separately before rejection at source validation. Its 245 failures represent unearned checks. Fixed sources and source screening do not sandbox hostile native code.

## Controls and native results

| Run | Pass | Fail | Reward | Failed regimes | Engine seconds | Host peak KiB | GPU sampled MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 245 | 0 | 1.0 | 0 | 3.2855 | 108960 | 174 |
| nop | 26 | 219 | 0.0 | 12 | 2.2407 | 109276 | 177 |
| bypass | 0 | 245 | 0.0 | blocked | 0 | — | — |
| static | 206 | 39 | 0.0 | 12 | 2.2322 | 109368 | 176 |
| archived | 194 | 51 | 0.0 | 12 | 9.5346 | 137060 | 176 |
| strong | 200 | 45 | 0.0 | 12 | 6.8518 | 137112 | 172 |
| replay | 245 | 0 | 1.0 | 0 | 3.1646 | 108960 | 174 |

Harbor 0.28.0 completed both trials with zero exceptions. Oracle verification took 30.627238 s and nop took 24.094765 s. The 600 s timeout gives 19.59× coverage. The engine cap is 120 s. Manual containers used two CPUs, a 3 GiB memory limit and no network. The oracle precision replay peaked at 568508416 cgroup bytes. RSS high-water marks and device process samples check the combined budget, subject to sampling gaps and GPU process visibility.

The static plan uses midpoint cuts with complete kernels. Archived runs the previous winner from b-controls/recheck with its own kernels. Strong extends its shuffled coordinate descent to three frequency exponents and five skew prices, with stronger sorted block waste scoring and correct oracle kernels to isolate planning. Both pass all 180 numerical checks.

## Planning budgets

Worst rows take each implementation's maximum over the twelve regimes. Headroom is one minus oracle divided by ceiling.

| Scope | Metric | Oracle | Strong | Archived | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|
| Pooled | L | 0.0823609339 | 0.1480543024 | 0.1511905892 | 0.108 | 23.74% |
| Pooled | R | 0.0823570663 | 0.1491989421 | 0.1503299096 | 0.108 | 23.74% |
| Pooled | B | 0.1685082873 | 0.2988358327 | 0.3010457774 | 0.216 | 21.99% |
| Pooled | S | 0.0256934851 | 0.0192836757 | 0.0194929122 | 0.039 | 34.12% |
| Pooled | W | 0.0024496393 | 0.0071536436 | 0.0091998696 | 0.0068 | 63.98% |
| Worst | L | 0.0824629698 | 0.1563406981 | 0.1594500574 | 0.109 | 24.35% |
| Worst | R | 0.0824142592 | 0.1563098756 | 0.1610426152 | 0.109 | 24.39% |
| Worst | B | 0.1685082873 | 0.3100828729 | 0.3162983425 | 0.218 | 22.70% |
| Worst | S | 0.0266823836 | 0.0214352283 | 0.0208433847 | 0.0398 | 32.96% |
| Worst | W | 0.0027587566 | 0.0103675371 | 0.0117659628 | 0.00695 | 60.31% |

The instrumented oracle replay reproduced every case. Maximum fractions of tolerance consumed were 2.04588589e-07 for raw weights and weighted counts and 4.831690603e-05 for answers. Remaining margins were 99.999980% and 99.995168%.

For a reproducible comparison, regenerate the first five panels with k = 0. The following values use the same generated inputs and exact panel weights.

* oracle L = 0.0823364285, R = 0.0823485982, B = 0.1685082873, S = 0.0254225943, W = 0.0025863980
* strong L = 0.1517607591, R = 0.1420290208, B = 0.3024861878, S = 0.0182099930, W = 0.0065172666
* archived L = 0.1469942762, R = 0.1451688146, B = 0.2969613260, S = 0.0183722562, W = 0.0101774458
