# Intermittent focal pacing in a cardiac sheet

## Submission boundary

Supply the body of `sheet::fill_injection_matrix` in `poly_utils.h` and the function `recover` in `estimate.py`. Keep all other code in place. Helpers in those two files are allowed. Verification takes those two source files into a clean directory with fixed copies of the harness. It compiles `g++ -std=c++17 -O2 transfer.cc -o out/transfer` and runs the transfer once for n=16. Python 3 runs the submitted estimator once per batch in a single interpreter. Use installed numerical packages and `sheet.py`. No persistent files, access to grading material, subprocesses from your estimator, network or external state. Code must be deterministic on two CPU threads and fit within 3 GiB including build, verifier and replay. The verifier timeout is 600 seconds including build, inputs and replay. Scientific accuracy determines the score within this budget.

## Mesh transfer

The insulated square has n by n uniform cells. Use cell widths as the spatial unit. Cell i = y n + x extends from (x,y) to (x+1,y+1), x and y zero-based integers, origin lower left, increasing y means increasing array row. Its four independent scalar values are ordered lower left, lower right, upper left, upper right. Coincident vertices on different cells remain distinct.

`partition(n)` visits groups of cell IDs from the packed tree. Each group has four independent coarse values at the corners of its tight axis-aligned bounding rectangle in the same corner order. Fill every fine row of the local transfer from these four values. Row a, column b for cell i occupies `blocks[16*i+4*a+b]`. Do not reorder blocks by visitation. Keep the partition and tree traversal unchanged. The verifier uses the original groups. For each group, applying the transfer to coarse corner samples of each of 1, X, Y and XY must give the fine corner samples of that field to absolute error at most 1e-10 in global cell-width coordinates. Output exactly 16 n² finite doubles. The fixed driver serializes the blocks as raw little-endian float64.

## Repeated pacing experiment

`recover(n, dt, rx, ry, blur, noise, sites, u, w, frames)` receives keyword arguments. Each of eight hidden regimes supplies one batch with n=16 and B=192 shots. Consecutive columns 4g through 4g+3 form one quartet, starting at column zero. All columns are available together. Quartets are independent and have no shared calibration or time history. The public smoke is a blank n=8, B=4, sites=1 shape check only.

* `dt` is the step duration in seconds (0.00014 to 0.00026). The positive axial diffusion numbers `rx,ry` each lie between 0.06 and 0.8 and include time step, membrane factors and inverse squared cell width.
* `u,w` are exact normalized voltage and recovery immediately before each shot. Both are float64 arrays of shape (4*n*n,B), row 4*i+a. Each shot starts afresh with spatially varying residual activation and refractoriness. Voltage varies from zero to a peak between 0.16 and 0.23. Recovery is positively correlated with voltage. The initial state is registered to the tissue grid.
* `sites` is the contact count, four or five. Each quartet uses one fixed array. Centers, widths, orientations, asymmetry and nominal strengths change between arrays. Centers are continuous inside the sheet and separated by at least 3.5 cell widths. Each profile is a nonnegative elliptical Gaussian with a weaker, shifted Gaussian shoulder. Main principal standard deviations span 0.58 to 1.90 cells. The shoulder has 8–15% of the mixture weight, a displacement of about 1–1.6 principal standard deviations and similar widths. Both components have unit peak before weighting. Each contact has a nominal multiplier in [0.34,0.67]. Its shot-specific multiplier includes small independent fluctuations of about 2–3% standard deviation, bounded by ±6% of nominal.
* Exactly one contact on one unknown shot of each quartet suffers a partial loss. Its fluctuating multiplier is further multiplied by an unknown factor in [0.22,0.67]. All other contacts remain intact. Positions and profiles do not move within the quartet. Sum the scaled profiles sampled at cell centers, with no compensation for boundary truncation, then cap at 0.8. This defines the true cell impulse. No fault label is supplied or requested.

## Optical acquisition

`frames` has shape (3,n*n,B), float64. Frame f=0,1,2 is an instantaneous exposure at (f+1) dt. Let v be the unblurred mean of the four local voltages in each cell at that step. Pixel i has nominal center r_i=(x+0.5,y+0.5) in tissue units and plane coordinates p_i=(1,2*r_ix/n-1,2*r_iy/n-1).

The camera can be repositioned between shots, even within one quartet. Each shot has a hidden translation s with each coordinate in [-0.65,0.65] cells and hidden log sensitivity coefficients c with absolute bounds (0.23,0.17,0.17). Both are fixed for its three frames. These changes are independent of the failed contact. The noiseless pixel value is

    K_ij = exp(-||r_j - r_i - s||² / (2 blur²))
    frame_fi = exp(p_i · c) sum_j(K_ij v_j) / sum_j K_ij + p_i · d_f

Here j runs over all sheet cells, without exterior extension. The known Gaussian spread `blur` is 0.5 to 1 cell. At zero displacement the normalized kernel is `sheet.camera(n,blur)`. The additive coefficients d_f vary independently per exposure and shot, with zero mean and standard deviations of 0.01 to 0.03 in voltage units.

`noise` is the known standard deviation of independent Gaussian read noise (0.005 to 0.012). About 2–7% of samples have additional signed transient corruption of order 0.1. Roughly 10–30% of pixels are missing independently, plus a localized occlusion up to 3 by 3 persistent over the shot. NaN means missing. Valid noisy values may lie outside the physical voltage range. Regimes vary tissue parameters, preactivation, footprint geometry, optical quality and artifact rates. Their settings, exact sampling laws, realizations and order are private.

## Required output and physical replay

Return a finite NumPy float64 array of shape (n*n,B), in the same cell and preparation order. Each entry is the normalized voltage impulse q contributed by the external current during the first interval only, inclusive bounds 0 through 0.8. This is a time-integrated local dose before tissue diffusion, with membrane scaling already included. There is no external current after step 1.

The authoritative tissue operators are in `sheet.py` and `native.cc`. `sheet.operators(n,rx,ry)` returns (M,A), the consistent mass and implicit system in common scaled units. These include the full cell and symmetric interior-face terms with no exterior flux. `sheet.reaction(u,w,dt)` returns the next recovery and the ionic current at the old voltage and new recovery. The physical balance at each step is

    A u_next = M (u_old - 100 dt current + applied)

where the applied impulse has the same value at all four local nodes of each cell. This specifies the forward experiment only. Hidden clean voltages use a double precision direct solve. For predicted doses the verifier uses your transfer P in a two-level preconditioner with coarse matrix PᵀAP, direct coarse solve and symmetric polynomial smoothing. The replay starts from the given state, with each prior voltage as the initial guess for the next solve. The full batch relative Frobenius residual must reach 1e-8 within 30 iterations per step. All unblurred predicted cell means at steps 1 through 7 must be finite and in [-0.2,1.25]. These are phantom stability limits.

For clarity, let b denote the right side of the balance equation, D the diagonal of A, and L the maximum absolute row sum of A divided rowwise by its diagonal. The preconditioner starts from zero. For j=1,3,5 in order, apply

    x ← x + D⁻¹ (b − A x) / [L (0.55 + 0.45 cos(j π/6))]

using the incoming residual as b. Add P (Pᵀ A P)⁻¹ Pᵀ (b − A x) and apply the same three sweeps in reverse. PCG uses one Frobenius inner product over the whole batch per scalar product. The coarse matrix must admit Cholesky factorization. Insulation also requires absolute summed imbalance |sum_i (M u_next − b)_i| ≤ 1e-5 over all nodal degrees of freedom per shot at each step, with b here the physical right side. These are numerical checks on the verifier's replay.

## Binary acceptance

Let e be the predicted impulse minus the true impulse, in cell order. RMS is the square root of the arithmetic mean of squares on the specified cells, or zero on an empty set. Full-sheet RMS includes all n² cells.

* **Core** is RMS(e) on cells with true impulse at least 0.22.
* **Spill** is RMS(e) on cells with true impulse strictly below 0.035.
* **Loss** measures the missed change on a partially failed shot. For each quartet let m be the cellwise arithmetic mean of e over its three intact shots. Compute full-sheet RMS(e_failed − m) once per quartet.
* **Intact** penalizes spurious changes while allowing genuine small fluctuations. Compute full-sheet RMS(e − m) separately for each of those three intact shots.
* **Late** is full-sheet RMS of the difference between predicted and true unblurred cell means at time 7 dt.
* **Charge** measures regional dose imbalance. Partition the sheet into 16 nonoverlapping 4 by 4 cell squares aligned at the origin. Sum e within each square, add the absolute values of the 16 sums and divide by the positive sum of all true cell impulses for the shot.

Within a regime, average Core, Spill, Late and Charge over all B shots, Loss over B/4 quartets and Intact over 3B/4 intact shots. The verifier uses the actual failure assignment for both contrast metrics. The pooled value is the unweighted arithmetic mean of the eight regime values. Both the pooled value and every individual regime value must be at most the corresponding limits below, compared without rounding.

| Metric | Pooled | Each regime |
|---|---:|---:|
| Core | 0.0194 | 0.0214 |
| Spill | 0.00215 | 0.00254 |
| Loss | 0.00338 | 0.00386 |
| Intact | 0.00174 | 0.00199 |
| Late | 0.00342 | 0.0045 |
| Charge | 0.0349 | 0.04 |

Reward is 1 only when every submission, interface, transfer, resource, replay and accuracy requirement passes. Otherwise reward is 0.
