# Optical pacing reconstruction

## Submission boundary

Supply the body of `sheet::fill_injection_matrix` in `poly_utils.h` and the function `recover` in `estimate.py`. Keep all other code in place. Helpers in those two files are allowed. Verification takes those two source files into a clean directory with fixed copies of the harness. It compiles `g++ -std=c++17 -O2 transfer.cc -o out/transfer` and runs the transfer once. Python 3 runs the submitted estimator once per batch in a single interpreter. Use installed numerical packages and `sheet.py`. No persistent files, access to grading material, subprocesses from your estimator, network or external state. Code must be deterministic on two CPU threads and fit within 3 GiB for the whole run. The verifier timeout is 600 seconds including build, inputs and replay. Scientific accuracy determines the score within this budget.

## Mesh transfer

The insulated square has n by n uniform cells. Use cell widths as the spatial unit. Cell i = y n + x extends from (x,y) to (x+1,y+1), x and y zero-based integers, origin lower left, increasing y means increasing array row. Its four independent scalar values are ordered lower left, lower right, upper left, upper right. Coincident vertices on different cells remain distinct.

`partition(n)` visits groups of cell IDs from the packed tree. Each group has four independent coarse values at the corners of its tight axis-aligned bounding rectangle in the same corner order. Fill every fine row of the local transfer from these four values. Row a, column b for cell i occupies `blocks[16*i+4*a+b]`. Do not reorder blocks by visitation. The grader uses the original groups. For each group, applying the transfer to coarse corner samples of each of 1, X, Y and XY must give the fine corner samples of that field to absolute error at most 1e-10 in global cell-width coordinates. Output exactly 16 n² finite doubles. The fixed driver serializes the blocks as raw little-endian float64.

## Observations

`recover(n, dt, rx, ry, blur, noise, sites, u, w, frames)` receives keyword arguments. Each hidden batch has n=16 and B=128 independent pulses in the same sheet configuration. The public smoke uses a smaller blank input for interface testing only. Each column represents a separate preparation. There is no temporal continuity between columns or calls.

* `dt` is the duration of one time step in seconds (0.00014 to 0.00026). `rx,ry` are positive dimensionless diffusion numbers along the two axes, each between 0.06 and 0.8. They already include the time step, membrane factors and inverse squared cell width.
* `u,w` are known normalized voltage and recovery immediately before the pulse, float64 arrays shaped (4*n*n,B), row 4*i+a. Each preparation may have spatially varying residual activation and refractoriness. These initial arrays are exact.
* `sites` is the number of active contacts in each preparation, between three and six. Their positions, orientations and strengths vary independently between preparations. Each creates a smooth, roughly bell-shaped, often elliptical spot with a weaker asymmetric shoulder. Centers are continuous inside the sheet, separated by at least 3 cell widths. Typical principal standard deviations range from 0.55 to 1.95 cells. Individual peak doses are roughly 0.25 to 0.70. Footprints can overlap and extend beyond the boundary. They are sampled at cell centers with no compensation for truncation. The summed impulse is limited to [0,0.8].
* `frames` has shape (3,n*n,B), float64. Frame f=0,1,2 is the exposure at time (f+1) dt, with no temporal integration or lag. Pixel i is centered on cell i. The camera first takes the four-corner mean in each cell and then applies `sheet.camera(n,blur)` on the left. Its isotropic Gaussian spread `blur` is in cell widths (0.5 to 1). Each row is normalized over the finite sheet. No wrapping, mirroring or exterior samples.
* Each exposure has its own unknown additive offset and linear spatial tilt in voltage units, generally a few hundredths across the field. `noise` is the standard deviation of independent zero-mean Gaussian read noise (0.005 to 0.012). A minority of pixels also have large signed transient errors. Missing data include both random losses and persistent occlusion. NaN means unobserved, including at borders. Valid noisy samples may lie outside the physical voltage range. All three frames can be used together.

## Required output and physical replay

Return a finite NumPy float64 array of shape (n*n,B), in the same cell and preparation order. Each entry is the normalized voltage impulse q contributed by the external current during the first interval only, inclusive bounds 0 through 0.8. This is a time-integrated local dose before tissue diffusion, with membrane scaling already included. There is no external current after step 1.

The authoritative tissue operators are in `sheet.py` and `native.cc`. `sheet.operators(n,rx,ry)` returns (M,A), the consistent mass and implicit system in common scaled units. These include the full cell and symmetric interior-face terms with no exterior flux. `sheet.reaction(u,w,dt)` returns the next recovery and the ionic current at the old voltage and new recovery. The physical balance at each step is

    A u_next = M (u_old - 100 dt current + applied)

where the applied impulse has the same value at all four local nodes of each cell. This specifies the forward experiment only. Hidden clean voltages use a double precision direct solve. For predicted doses the verifier uses your transfer P in a two-level preconditioner with coarse matrix PᵀAP, direct coarse solve and symmetric polynomial smoothing. The replay starts from the given state, with each prior voltage as the initial guess for the next solve. The full batch relative Frobenius residual must reach 1e-8 within 30 iterations per step. All clean, unblurred predicted cell means at steps 1 through 7 must be finite and in [-0.2,1.25]. These are phantom stability limits.

## Binary acceptance

Let e be predicted minus true impulse. Compute the following five losses per preparation. RMS is the square root of the arithmetic mean of squares on the indicated set, or zero on an empty set.

1. Core is RMS(e) on cells with true impulse at least 0.22.
2. Spill is RMS(e) on cells with true impulse strictly below 0.035.
3. Edge is the RMS of e[j] minus e[i] on all horizontally and vertically adjacent cell pairs, once per unordered pair, no exterior edges or division by distance.
4. Late is RMS of the error in unblurred cell means over the whole sheet at time 7 dt.
5. Charge measures regional dose imbalance. Partition the sheet into 16 nonoverlapping 4 by 4 cell squares aligned at the origin. Sum e within each square, add the absolute values of the 16 sums and divide by the sum of all true cell impulses (positive).

Average each loss over preparations in a regime. The pooled value is the unweighted arithmetic mean of the 12 regime values. Both the pooled and every single regime value must be at most the corresponding limits below, without rounding. There are no rankings or tie breaks.

| Loss | Pooled | Each regime |
|---|---:|---:|
| Core | 0.0264 | 0.0309 |
| Spill | 0.00336 | 0.004 |
| Edge | 0.01286 | 0.01565 |
| Late | 0.00249 | 0.00362 |
| Charge | 0.0355 | 0.0438 |

Reward is 1 only when every interface, transfer, stability and accuracy check passes. Otherwise reward is 0.
