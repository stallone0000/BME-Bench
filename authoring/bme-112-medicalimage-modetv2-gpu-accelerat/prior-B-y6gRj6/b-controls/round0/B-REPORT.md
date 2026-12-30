# Role B independent verification

**Needs Role A repair.** The refined classical implementation earned 1.0 twice with identical scores on every pair. The original classical control failed only two mean limits. These independent workloads leave too much margin to certify discrimination. This finding applies to the frozen suite and does not establish that the public limits alone cause the problem.

## Blind review and design

All eleven public hashes matched the handoff. No identifying provenance, internal paths or URLs were found. The authorized ARM64 imaging GPU base inherits root. The CUDA dot product and attention displacement reduction, spatial transformer and scaling and squaring correspond to the upstream kernel and models_cuda_diff.py. The public contract specifies the direction, masks, quantile, boundary conditions and reduction rules. No unresolved scoring ambiguity was found.

I moved the preexisting tests aside unread and froze the new suite before oracle execution. An initial Harbor run failed on an unstable whole-library hash. Recompiling unchanged CUDA source yielded different shared object bytes and identical device code. I replaced that check with a hash of .nv_fatbin and retained all three required source hashes. The final manifest is b-controls/freeze.sha256. The workloads and limits stayed fixed throughout.

Six equally weighted regimes each contribute two subjects. They cover MR bias, respiratory CT motion, thick-slice MR with 16 and 56 voxel boundaries, CT streaks, focal MR contrast changes and noisy CT. Independent seeds drive tissue inclusions, multiscale texture, contrast, noise and deformation phases. A padded material atlas supplies both acquisitions. Inverse iteration checks the residual below 1e-9 voxel. Ground truth self-tests gave zero tissue, interface and volume errors. A reflected grid gave determinant −1 and opposing translations gave zero cycle and bending.

The parent keeps targets and labels while a fresh isolated worker runs the audited decoder on CUDA. It checks native launches, tensor validity, mutation and zero-mode sensitivity through the installed schedule. The parent checks field length and finiteness, computes float64 metrics and tests positive Jacobians everywhere. Invalid submissions, missing outputs and timeouts fail closed. The resource estimate sums worker peak RSS and peak PyTorch reserved memory conservatively. This is a process estimate, not whole-system accounting. The same-container verifier assumes the contract's prohibitions on tampering and caller inspection.

## Controls and native runs

| Run | Pass | Fail | Reward | Harbor verification seconds |
|---|---:|---:|---:|---:|
| oracle | 13 | 0 | 1.0 | 6.075744 |
| nop | 0 | 13 | 0.0 | 4.30214 |
| standalone-bypass | 0 | 13 | 0.0 | — |
| naive | 0 | 13 | 0.0 | — |
| strong-competent-baseline | 12 | 1 | 0.0 | — |
| strong-refined | 13 | 0 | 1.0 | — |

Counts include 12 pair checks and one mandatory aggregate check. Both final Harbor 0.28.0 Docker jobs completed with zero errors. The 600 s timeout exceeds 98 times the oracle verification time. Other controls used offline GPU Docker with the same tests. Round zero has no prior winner.

The starter raises NotImplementedError. The independent center-of-mass substitution is rejected by the pyramid hash. Naive local pooling misses every mean limit. The first classical control couples two patch SSD heads with symmetric optical flow, inverse consistency and diffusion. It passes all pair caps but misses mean tissue and interface accuracy. The refined control uses replicated borders, a match bias against padding, local residual detrending and revised force and smoothing weights. Both classical controls execute 156 native calls. The refined one passes all six families and the mean. Reproduce with b-controls/run.sh strong-refined.

## Continuous limits

Headroom is (limit − oracle) / limit. Worst means the maximum over the twelve pairs for each implementation independently.

| Metric | Reduction | Oracle | First classical | Refined | Limit | Oracle margin |
|---|---|---:|---:|---:|---:|---:|
| tissue | mean | 0.154488060 | 0.605814943 | 0.491947196 | 0.555 | 72.16% |
| tissue | worst | 0.245691204 | 0.754572287 | 0.592635086 | 0.84 | 70.75% |
| interface | mean | 0.261590057 | 1.107179753 | 0.923848226 | 0.93 | 71.87% |
| interface | worst | 0.396958949 | 1.335561994 | 1.153961551 | 1.37 | 71.02% |
| volume | mean | 0.037078104 | 0.069593185 | 0.056814010 | 0.104 | 64.35% |
| volume | worst | 0.055288447 | 0.098401893 | 0.081257435 | 0.138 | 59.94% |
| cycle | mean | 0.005966192 | 0.008983186 | 0.007671206 | 0.0182 | 67.22% |
| cycle | worst | 0.010133269 | 0.011380735 | 0.009529512 | 0.0265 | 61.76% |
| bend | mean | 0.015032821 | 0.016510864 | 0.014944661 | 0.0302 | 50.22% |
| bend | worst | 0.021260157 | 0.021397161 | 0.019408785 | 0.0363 | 41.43% |

Oracle minimum determinant 0.69672191, peak reserved 515899392 bytes, combined estimate 1942290432 bytes.

Refined minimum determinant 0.44228504, peak reserved 473956352 bytes, combined estimate 1725906944 bytes.

The smallest oracle margin across the ten accuracy and regularity limits exceeds the preferred 15–24% range. Recalibrate motion complexity and acquisition variation against both full implementations before another independent review. Preserve the physical definitions and rerun both native jobs.
