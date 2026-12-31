# Gated microvascular reconstruction

## Execution and boundaries

The entry point is the existing Python class `syn.pipenet`. Edit the two static methods below `    # BEGIN EXTENSION` in `/workspace/syn.py`. Keep that marker and all bytes before it unchanged. The prefix is integrity checked and used to generate the calibration data. Helpers may follow the methods or live in importable modules in the workspace. The grader imports the module once and calls both methods. No separate executable is invoked. Use deterministic, offline CPU computations. The image includes NumPy and SciPy. Leave code readable to the unprivileged evaluation subprocess. The full exercise has 600 seconds on two CPUs. Keep total memory below 3 GiB. Do not inspect grading files, other processes or hidden state. Only the arguments are data. Treat arrays as read-only. No cross-acquisition information is needed or permitted except caching the common calibration.

All arrays use zero-based indices in the axis order shown. Return finite real floating arrays. There is no rounding or sorting of results. Alternative solutions and ties are evaluated by the same continuous losses. The smoke check uses a degenerate, miniature example for shape testing only.

## Blood-spin calibration

`encode(walk, gradients, dt) -> magnitudes` is called for each network and each ordered inflow knot. The supplied hydraulic and transport engine constructs these walks. Each walk has shape (3,L,S) with Cartesian coordinates in mm, 3 axes x,y,z in that order, L time points and S equally weighted blood spins. A walk uses the network frame, including accumulated translation on passage through an outlet into the next copy. Positions are continuous across outlets. No wrapping back into a bounding box. Time samples are exactly j times dt seconds for j from 0 through L−1, inclusive. Gradients have shape (A,3,L), in T/mm, aligned to the same samples. The arrays already include signed lobes, gaps and trailing zeros. Use every sample once, including both endpoints, without interpolation, extrapolation, additional weighting or padding. The target is the dimensionless magnitude of the ensemble signal defined by the supplied `Traj2Signal` for each gradient, in input order. Return shape (A,). Absolute error must be at most 1e-7 for every entry. Phase is not returned. L=201, dt=0.0005 s, S=384, A=84 in evaluation.

The resulting bank is passed to the inverse operator as `spectra`, shape (N,K,A). N=15 indexes different capillary graphs in arbitrary order. K=12 indexes equally spaced inflow knots in increasing order. Matching `properties` has shape (N,K,4) with last axis

1. inlet volume rate in mm³/s
2. mean absolute segment speed in mm/s
3. population standard deviation of absolute segment speed in mm/s
4. mean count of segments visited per spin in 100 ms, including the initial segment and each entry through the final sample, including repetitions.

Speed moments count every conducting segment equally. Use these supplied quantities as the calibration standard. They already incorporate the graph orientation, radii, routing, viscosity and seeding. Knots are separate quasi-steady simulations. Cardiac phase does not index into a walk.

## Acquisition

`reconstruct(y, b, x, sigma, spectra, properties) -> (f, d, w, gain)`

One call represents an entire gated acquisition. All phases are available together. No causal restriction. Independent acquisitions share the calibration. The first axis of y enumerates V=512 voxel centers along a registered line in increasing scanner coordinate x, evenly spaced from −1 to 1 inclusive. Spatial endpoints are distinct with no wrap or implied padding. The second axis is T=8 equally spaced cardiac bins in forward order from phase 0 through 7/8, repeated cyclically. The last axis enumerates M=78 shots per phase. `b` is a length M vector in s/mm², reused in the same column order at every phase. Equal b does not imply equal encodings. `sigma` is the additive thermal noise standard deviation in baseline-normalized units.

For each voxel the true network index is fixed across phases. Within each phase the vascular response is a convex interpolation of the two neighboring flow knots of that network, linear in flow, with no extrapolation. At a knot use its exact response. True flow is pulsatile, generally dominated by a single cycle with weaker second harmonic, small irregular fluctuations and possible saturation at the bank edges. Phase offsets, pulsatility, mean flow and anatomy can vary independently between adjacent voxels. There is no assumption of smooth anatomy in x.

Let B[v,t,m] denote the pure blood magnitude. At b=0 it is one. At 0<b≤100 it is the interpolated calibration magnitude, using the first 60 columns of spectra in the order of those shots in b. At b>100 (tissue control shots) it is zero by design. The final 24 calibration columns are additional vascular contrasts with no observed y. They are evaluated without tissue or gain.

The ideal normalized signal is

    s[v,t,m] = (1−f[v]) exp(−b[m] d[v]/1000) + f[v] B[v,t,m].

Here f is the vascular fraction at b=0 and d is isotropic tissue diffusivity in µm²/ms. Both are constant within an acquisition for each voxel. The data are real-valued, with no magnitude rectification after noise. Observed y equals gain times s plus independent zero-mean Gaussian thermal noise and occasional additive impulsive contamination of either sign. Missing entries are NaN, including possible losses at b=0. No other input is missing. Retain the original normalization.

For each phase and shot, the gain is one plus an affine function of x plus a possible constant offset on a single contiguous interval of voxel centers. The affine intercept and slope separately average to zero over the eight phases for each shot. The interval offset has no such constraint. It may have either sign. Its boundaries, amplitude and presence vary across phases and shots. This field acts on both compartments. Impulses are independent measurement errors and are excluded from the true gain. Reconstruct the field even at missing entries. Expect varying perfusion, diffusion, dropout, noise and motion burdens. No per-case artifact labels or exact statistical priors are supplied.

## Admissibility and grading

Return the following four arrays in order. Bounds are inclusive.

* f (V,) in [0,0.5] and d (V,) in [0.2,3] in the units above.
* w (V,T,N,K), each entry in [0,1]. At every voxel and phase the sum over networks and knots must differ from 1 by at most 1e-6. At each voxel and network, the maximum over phases of its summed knot mass minus the minimum must be at most 1e-6. Uncertain estimates can distribute mass over multiple networks and knots. Predictions are evaluated using the actual weights, without renormalization.
* gain (V,T,M) in [0.45,1.55]. Only bounds, shape, finiteness and accuracy are tested for this field.

For any bank quantity H[n,k,...], the prediction at (v,t) is the sum of w[v,t,n,k] times H[n,k,...] over n,k. The truth uses the physical interpolation weights above. Let U refer to property 2, C to property 4, and R to the 24 unobserved vascular contrasts, each expanded using this rule. Define ΔC[v,t] = C[v,(t+1) mod T] − C[v,t]. Each metric is the arithmetic mean of the absolute difference of the predicted and true indicated quantities over all indicated indices, including missing measurements. Each regime averages the three independent acquisition scores equally. Pooled scores are unweighted means over the 12 regimes. Peak scores are componentwise maxima over those regimes.

| Quantity | Indices | Pooled ceiling | Peak ceiling |
|---|---|---:|---:|
| f | v | 0.000825 | 0.00105 |
| d (µm²/ms) | v | 0.00481 | 0.00629 |
| U (mm/s) | v,t | 0.157 | 0.231 |
| ΔC (segments) | v,t | 0.395 | 0.536 |
| R | v,t,contrast | 0.00385 | 0.00553 |
| gain | v,t,m | 0.000603 | 0.00079 |

Reward is 1.0 exactly when the integration, encoding, array and physical constraints hold, all calls complete, and all twelve ceilings are met (≤, using unrounded values). Otherwise reward is 0.0. Runtime within the timeout does not affect the score.
