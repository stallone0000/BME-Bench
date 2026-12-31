# Focal pacing under moving, time-integrating optics

## Submission boundary

Supply the body of `sheet::fill_injection_matrix` in `poly_utils.h` and the function `recover` in `estimate.py`. Keep all other code in place. Helpers in those two files are allowed. Verification takes those two source files into a clean directory with fixed copies of the harness. It compiles `g++ -std=c++17 -O2 transfer.cc -o out/transfer` and runs the transfer once for n=16. Python 3 runs the submitted estimator once per batch in a single interpreter. Two independent fresh interpreters also process the same B=8 prefix of one batch. The maximum absolute difference across these two outputs must be at most 1e-10. Use installed numerical packages and `sheet.py`. Do not access grading material, the network or external state. Code must be deterministic on two CPU threads and fit within 3 GiB including build, verifier and replay. The verifier timeout is 600 seconds including build, inputs and replay. The two builds (partition probe and transfer driver) each have 60 seconds. The partition and transfer runs have 15 and 30 seconds respectively. The estimator has 420 seconds total across the eight batches, plus up to 60 seconds for each repeatability probe, subject to the overall limit. These are wall times. The sum of the verifier and main estimator peak resident sizes must also be at most 3072 MiB. Builds, transfer and estimation run unprivileged. Use only the provided function arguments as experimental data. The estimator must not create files, launch processes or open connections. The harness writes the outputs.

## Mesh transfer

The insulated square has n by n uniform cells. Use cell widths as the spatial unit. Cell i = y n + x extends from (x,y) to (x+1,y+1), x and y zero-based integers, origin lower left, increasing y means increasing array row. Its four independent scalar values are ordered lower left, lower right, upper left, upper right. Coincident vertices on different cells remain distinct.

`partition(n)` visits groups of cell IDs from the packed tree. Each group has four independent coarse values at the corners of its tight axis-aligned bounding rectangle in the same corner order. Fill every fine row of the local transfer from these four values. Row a, column b for cell i occupies `blocks[16*i+4*a+b]`. Do not reorder blocks by visitation. Keep the partition and tree traversal unchanged. The verifier uses the original groups. For each group, applying the transfer to coarse corner samples of each of 1, X, Y and XY must give the fine corner samples of that field to absolute error at most 1e-10 in global cell-width coordinates. Output exactly 16 n² finite doubles. The fixed driver serializes the blocks as raw little-endian float64.

## Repeated pacing experiment

`recover(n, dt, rx, ry, blur, noise, sites, u, w, frames)` receives keyword arguments. Each of eight hidden regimes supplies one batch with n=16 and B=192 shots. Consecutive columns 4g through 4g+3 form one quartet, starting at column zero. All columns of the current batch are available together. Quartets are independent and have no shared calibration or time history. The public smoke is a blank n=8, B=4, sites=1 shape check only.

* `dt` is the step duration in seconds (0.00014 to 0.00026). The positive axial diffusion numbers `rx,ry` each lie between 0.06 and 0.8 and include time step, membrane factors and inverse squared cell width.
* `u,w` are exact normalized voltage and recovery immediately before each shot. Both are float64 arrays of shape (4*n*n,B), row 4*i+a. Each shot starts afresh with spatially varying residual activation and refractoriness. Voltage varies from zero to a peak between 0.16 and 0.23. Recovery is positively correlated with voltage. The initial state is registered to the tissue grid.
* `sites` is the contact count, four or five. Each quartet uses one fixed array. Centers, widths, orientations, asymmetry and nominal strengths change between arrays. Centers are continuous inside the sheet and separated by at least 3.5 cell widths. Each profile is a nonnegative elliptical Gaussian with a weaker, shifted Gaussian shoulder. Main principal standard deviations span 0.58 to 1.90 cells. Both Gaussians share orthogonal principal axes. The shoulder has weight α in [0.08,0.15], the main component has weight 1−α. In local principal coordinates z relative to the main center, the main profile is exp(−0.5 Σ_i (z_i/σ_i)²). For the shoulder replace z by z−δ and σ_i by h_i σ_i, where sqrt(Σ_i (δ_i/σ_i)²) is in [1,1.6] with arbitrary direction and each h_i is in [0.9,1.12]. Both components have unit peak before weighting. Each contact has a nominal multiplier in [0.34,0.67]. Its shot-specific multiplier includes small independent fluctuations of about 2–3% standard deviation, bounded by ±6% of nominal.
* Exactly one contact on one unknown shot of each quartet suffers a partial loss. Its fluctuating multiplier is further multiplied by an unknown factor in [0.22,0.67]. All other contacts remain intact. Positions and profiles do not move within the quartet. Sum the scaled profiles sampled at cell centers, with no compensation for boundary truncation, then cap at 0.8. This defines the true cell impulse. This shot is called the loss shot.
* Exactly one **different** shot in that quartet has an optical shadow at one contact. The shadowed site can be the same site as the electrical failure on the loss shot. The entire shadow shot is electrically intact. The remaining two shots, called quiet shots, have neither event. All four retain the usual amplitude fluctuations and optical variability. Neither event is labelled. Return doses only.

## Optical acquisition

`frames` has shape (3,n*n,B), float64. Frames f=0,1,2 end at (f+1) dt. Let v_tj be the mean of the four local voltages in cell j at step t, including the supplied initial field at t=0. Pixel i has nominal center r_i=(x+0.5,y+0.5) in tissue units and plane coordinates p_i=(1,2*r_ix/n−1,2*r_iy/n−1).

Each shot has a hidden exposure setting λ, mid-frame translation s, translation increment a and log sensitivity coefficients c. The exposure is a weighted integration of consecutive voltage states. The same exposure setting is used on all three frames of that shot. Two shutter modes give λ in [0.02,0.15] or [0.34,0.47]. The mode can switch between any two shots. Each component of s is in [−0.65,0.65] cells and each component of a is in [−0.5,0.5] cells per exposure. The absolute bounds on c are (0.23,0.17,0.17).

The shadow is fixed in tissue coordinates. On a shadow shot, let μ be the main center of the shadowed contact and D in [0.4,0.75] its hidden fractional depth. At all three exposures the collection factor is T_j = 1 − D exp(−||r_j − μ||² / 8). On every other shot T_j = 1. This factor acts on the entire local optical signal including residual tissue activation. It has no effect on the physical trajectory. The noiseless camera model is

    L_fj = T_j ((1−λ) v_(f+1),j + λ v_fj)
    K_fij = exp(−||r_j − r_i − s − (f−1) a||² / (2 blur²))
    frame_fi = exp(p_i · c) sum_j(K_fij L_fj) / sum_j K_fij + p_i · d_f

Here j runs over all sheet cells, without exterior extension. The known Gaussian spread `blur` is 0.5 to 1 cell. At zero net displacement the normalized kernel is `sheet.camera(n,blur)`. The additive coefficients d_f vary independently per exposure and shot, with zero mean and standard deviations of 0.01 to 0.03 in voltage units.

`noise` is the known standard deviation of independent Gaussian read noise (0.005 to 0.012). About 2–7% of samples have additional signed transient corruption of order 0.1. Roughly 10–30% of pixels are missing independently, plus a localized occlusion up to 3 by 3 persistent over the shot. NaN means missing. Valid noisy values may lie outside the physical voltage range. Regimes vary tissue parameters, preactivation, footprint geometry, optical quality, artifact rates, motion along each axis, shutter mode frequencies, shadow depth and the frequency with which the two events affect the same contact. Their settings, exact sampling laws, realizations and order are private.

## Required output and physical replay

Return a finite NumPy float64 array of shape (n*n,B), in the same cell and shot order. Each entry is the normalized voltage impulse q contributed by the external current during the first interval only, inclusive bounds 0 through 0.8. This is a time-integrated local dose before tissue diffusion, with membrane scaling already included. There is no external current after step 1.

The authoritative tissue operators are in `sheet.py` and `native.cc`. At each node w_next = (w_old + 40 dt u_old)/(1 + 4 dt) and current = 19.5 u_old (u_old − 0.013)(u_old − 1) + w_next. The explicit assembly in `sheet.operators` defines every matrix entry and the face orientation. `sheet.operators(n,rx,ry)` returns (M,A), the consistent mass and implicit system in common scaled units. These include the full cell and symmetric interior-face terms with no exterior flux. `sheet.reaction(u,w,dt)` returns the next recovery and the ionic current at the old voltage and new recovery. The physical balance at each step is

    A u_next = M (u_old - 100 dt current + applied)

where the applied impulse has the same value at all four local nodes of each cell. This specifies the forward experiment only. Hidden clean voltages use a double precision direct solve. For predicted doses the verifier uses your transfer P in a two-level preconditioner with coarse matrix PᵀAP, direct coarse solve and symmetric polynomial smoothing. The replay starts from the given state, with each prior voltage as the initial guess for the next solve. The full batch relative Frobenius residual must reach 1e-8 within 30 iterations per step. All unblurred predicted cell means at steps 1 through 7 must be finite and in [-0.2,1.25]. These are phantom stability limits.

For clarity, let b denote the right side of the balance equation, D the diagonal of A, and L the maximum absolute row sum of A divided rowwise by its diagonal. The preconditioner starts from zero. For j=1,3,5 in order, apply

    x ← x + D⁻¹ (b − A x) / [L (0.55 + 0.45 cos(j π/6))]

using the incoming residual as b. Add P (Pᵀ A P)⁻¹ Pᵀ (b − A x) and apply the same three sweeps in reverse. PCG uses one Frobenius inner product over the whole batch per scalar product. The coarse matrix must admit Cholesky factorization. Insulation also requires absolute summed imbalance |sum_i (M u_next − b)_i| ≤ 1e-5 over all nodal degrees of freedom per shot at each step, with b here the physical right side. These are numerical checks on the verifier's replay.

## Binary acceptance

Let e be the predicted impulse minus the true impulse, in cell order. RMS is the square root of the arithmetic mean of squares on the specified cells, or zero on an empty set. Full-sheet RMS includes all n² cells.

* **Core** is RMS(e) on cells with true impulse at least 0.22.
* **Spill** is RMS(e) on cells with true impulse strictly below 0.035.
* For each quartet let m be the cellwise arithmetic mean of e over just its two quiet shots. All three contrast metrics use the true event assignments.
* **Loss** is sqrt(1 + rx + ry) times full-sheet RMS(e_loss − m) once per quartet. It measures missed electrical change.
* **Intact** is full-sheet RMS(e − m) separately for each of the three electrically intact shots, including the shadow shot. It penalizes false changes under both ordinary and shadowed optics. The reference m always excludes the shadow shot.
* **Quiet** is full-sheet RMS(e − m) separately on each of the two quiet shots. It measures spurious variation and missed fluctuations.
* **Late** is sqrt(1 + rx + ry) times the full-sheet RMS of the difference between predicted and true unblurred cell means at time 7 dt. The common dimensionless scoring weight on Loss and Late places more emphasis on the electrical event and its delayed response in sheets with stronger spatial smoothing. Apply it to both metrics before averaging for either set of limits. It does not change the physical replay.

Within a regime, average Core, Spill and Late over B shots, Loss over B/4 quartets, Intact over 3B/4 shots, and Quiet over B/2 shots. The pooled value is the unweighted arithmetic mean of the eight regime values. Both the pooled value and every individual regime value must be at most the corresponding limits below, compared without rounding.

| Metric | Pooled | Each regime |
|---|---:|---:|
| Core | 0.02195 | 0.02485 |
| Spill | 0.00224 | 0.00268 |
| Loss | 0.0049 | 0.0059 |
| Intact | 0.00204 | 0.00234 |
| Late | 0.0049 | 0.0059 |
| Quiet | 0.00158 | 0.00173 |

Reward is 1 only when every submission, interface, transfer, resource, replay and accuracy requirement passes. Otherwise reward is 0.
