# Causal masked multi-echo volume reconstruction

## Entry point and boundaries

Edit `volume.py` starting at the line `    def forward_decoder(self, y, packet):`. Retain that signature, all bytes before that line, and the full contents of `windows.py` and `run.py`. The verifier checks these three fixed regions and rejects an unchanged volume module. Put additional imports inside the method or in new local files. The supplied runner invokes the module once per clip, without gradient recording. Each result must depend only on that clip. Use deterministic CPU computation. Do not modify the inputs, intercept the runner, inspect other files for answers, change module bindings, override fixed methods on `Volume`, or implement a separate executable. All 336 suite clips plus boundary and causality checks share a 600 s verifier budget, including data preparation and scoring. Stay below 3 GiB total memory. There is no speed score.

Inputs to the method are a CPU `torch.float64` tensor `y[E,D,H,W,T]` and a dictionary of NumPy arrays. All indexing is zero based. `E = 3`. The first three spatial indices follow the supplied map axes in order, with positive direction toward increasing index, voxel centers at integers, and spacing 2 mm in each direction. The second spatial axis (index `1`, length `H`) is the phase-encode axis. The third spatial axis (index `2`, length `W`) is the slice axis. The voxel at `(0,0,0)` is the origin of this aligned crop. `D,H,W` are even, 4 through 12. `T` is 8 through 48. Time is last.

Return a finite CPU `torch.float64` tensor of shape `[2,D/2,H/2,W/2,T,8]`. Its first grid is the BOLD contribution `B` at a 30 ms echo. Its second is the echo-independent log-amplitude change `N`. Both are in log percent (100 times natural log signal ratio), in the aligned reference anatomy at the reference clock, free of scanner drift, anatomical warp contrast, and Jacobian intensity modulation. Patch `(i,j,k,t)`, channel `4a+2b+c` represents voxel `(2i+a,2j+b,2k+c,t)` for `a,b,c in {0,1}`. The fixed module expands these patches to `[2,D,H,W,T]`. The runner alone handles files.

## Strict fixed-lag causality

Reconstruction must satisfy a strict fixed-lag causal streaming constraint with latency `L = 2` frames. For every reference frame `t` (`0 <= t < T`), the returned outputs `(B[..., t], N[..., t])` may depend only on the static calibration fields (`shape[:3]`, `te`, `tr`, `timing`, `nav_sd`, `anat`, `b0_basis`, `b0_motion`, `b0_amp`, `b0_tau`, `pe_scale`, `maps`, `split`, `amp`, `tau`, `coil`, `sd`) and the time-indexed inputs (`y`, `delta`, `nav_drift`, `design`, `drift`) at frame indices `0, 1, ..., min(t + 2, T - 1)`. Outputs for frames `0 .. t` must not depend on the clip length `T` (for any `T >= t + 3`) or on any observation, navigator reading, or regressor at frame indices strictly greater than `t + 2`.

The verifier checks this constraint directly under both future-frame perturbation (altering time-indexed inputs strictly after `t_c + 2`) and prefix truncation (truncating the clip to length `T_tr = t_c + 3 >= 8` with repacked tokens). In both tests, the maximum absolute difference on frames `0 .. t_c` must be at most `1e-10` log percent.

## Packet contents

Floating arrays use `float64`. Integer arrays use `int64`. Scalars have shape `()`. Every entry is finite except missing observations.

| Key | Shape | Meaning |
|---|---|---|
| shape | 4 | `D,H,W,T`, integers |
| tokens | E,L,32,8 | Encoded patches, already restored to `y` by the module |
| shift | E,4 | Integer window offsets, also handled by the module |
| te | E | Echo times in ms, increasing, 8 to 55 |
| tr | () | Frame period in seconds, 0.7 to 1.1 |
| timing | W | Causal slice acquisition lead fraction for each scanner slice, in `[0,1)` |
| delta | T,3 | Noisy, biased/drifting, occasionally glitched scanner motion-navigator readings in voxels |
| nav_drift | U,T | Navigator calibration and thermal drift temporal basis with scale in voxels |
| nav_sd | 3 | Positive nominal navigator measurement noise SD per axis in voxels |
| anat | D,H,W | Calibrated reference anatomical log-intensity map `A0` in log percent |
| b0_basis | R,D,H,W | Calibrated spatial off-resonance phase-encode shift modes along axis 1 (`H`), in voxels per unit coefficient at unit `pe_scale` |
| b0_motion | R,3 | Calibrated linear coupling from true head displacement to off-resonance mode coefficients |
| b0_amp, b0_tau | R each | Positive residual off-resonance mode SD and correlation time in seconds |
| pe_scale | E | Nonzero signed phase-encode distortion scale per echo (alternating polarity across echoes) |
| maps | K,D,H,W | Calibrated spatial modes in log percent per unit coefficient |
| split | () | Integer `M` with `0 < M < K`, first `M` modes for `B` and remaining modes for `N` |
| design | K,T,Q | Mode-specific time regressors including their scales |
| amp, tau | K each | Positive residual coefficient SD and correlation time in seconds |
| coil | J,D,H,W | Scanner-fixed receiver patterns |
| drift | P,T | Receiver drift terms with scale in log percent |
| sd | E | Positive nominal measurement noise SD in log percent |

`K` is at most 16. `J`, `P`, and `Q` each range from 1 to 6. `R` ranges from 1 to 4. `U` ranges from 1 to 3. At each voxel and time `y` contains the transmitted reading or `NaN`. All eight channels of a masked patch are absent together. Coverage varies with signal redundancy in local spatial and temporal neighborhoods. Masks may differ between echoes. Complete frame gaps (including consecutive missing frames) and spatially contiguous gaps occur. No positive minimum coverage applies to any individual voxel, slice, echo, or frame.

For clarity, the packet layout pads the four patch-grid axes on their high ends to multiples of `(2,2,2,4)`, rolls by minus the echo's shift, and splits into non-overlapping windows of that size. `L` is the product of window counts. Windows and their internal coordinates are both flattened in row-major order with time fastest. The roll is cyclic on the padded grid only for packing. Padding is unavailable and discarded after inverse roll. No physical boundary is periodic.

## Signal, kinematics, susceptibility, and acquisition

### Latent functional fields

At each frame `B` and `N` are linear combinations of their respective spatial maps: `B[..., t]` lies in `span(maps[:M])` and `N[..., t]` lies in `span(maps[M:])`. Each mode has one coefficient per reference frame. Modes are independent with zero ensemble mean. For mode `k`, the time course consists of the supplied `design[k]` columns times independent standard normal amplitudes, plus an independent centered Gaussian fluctuation. For frame indices `i,j`, the fluctuation covariance is

    amp[k]^2 * (exp(-0.5 * ((i - j) * tr / tau[k])^2) + 0.0001 * I[i = j]).

The design reflects task responses or physiological modulation. A clip need not have zero temporal mean. The amplitudes and fluctuations are unknown. No map normalization or temporal standardization is implicit.

### Unknown head motion and navigator telemetry

The true scanner-to-reference head translation `delta_true[t]` in `[-2, 2]^3` voxels evolves across frames as a smooth trajectory that may include occasional abrupt involuntary steps or jerks. The true trajectory `delta_true` is unknown. The packet array `delta[T, 3]` contains scanner motion-navigator telemetry generated as

    delta[t, c] = delta_true[t, c] + sum_u nav_drift[u, t] * B_nav[u, c] + eps_nav[t, c],

where `B_nav[u, c]` has independent standard normal entries fixed throughout the clip and `eps_nav[t, c]` is independent centered Gaussian noise with SD `nav_sd[c]`. Unflagged navigator glitches (spurious large offsets or frozen-reading holds) may additionally corrupt a subset of frames.

### Coupled dynamic off-resonance distortion and spin-density conservation

True head motion couples linearly to dynamic off-resonance susceptibility field coefficients `psi[R, T]`:

    psi[r, t] = sum_{c=0}^{2} b0_motion[r, c] * delta_true[t, c] + eta[r, t],

where each residual trajectory `eta[r, :]` is an independent centered Gaussian process with covariance

    b0_amp[r]^2 * (exp(-0.5 * ((i - j) * tr / b0_tau[r])^2) + 0.0001 * I[i = j]).

The dynamic phase-encode displacement field along spatial axis 1 (`H`) is

    w(v, t) = sum_{r=0}^{R-1} b0_basis[r, v] * psi[r, t].

Let `d_j w(i, j, z, t)` be the discrete partial derivative of `w` along axis 1 (`j` in `0 .. H-1`), defined by first-order one-sided differences at the boundaries (`w(i,1,z,t) - w(i,0,z,t)` at `j = 0`, `w(i,H-1,z,t) - w(i,H-2,z,t)` at `j = H - 1`) and second-order central differences in the interior (`0.5 * (w(i,j+1,z,t) - w(i,j-1,z,t))` for `0 < j < H - 1`), matching `numpy.gradient(w, axis=1)`. For echo `e`, the physical phase-encode Jacobian determinant is

    J[e, v, t] = 1 + pe_scale[e] * d_j w(v, t),

which satisfies the diffeomorphic non-folding condition `J[e, v, t] > 0` everywhere in every valid realization.

### Warped backward-causal slice sampling and observations

Reference frame `t` is anchored at time `t * tr`. All echoes for scanner slice `z` in frame `t` share the causal acquisition time `(t - timing[z]) * tr`, within `((t - 1) * tr, t * tr]`. For echo `e`, scanner voxel `v = (i, j, z)` at frame `t` samples the reference anatomical point

    p_e(v, t) = (i + delta_true[t, 0], j + delta_true[t, 1] + pe_scale[e] * w(v, t), z + delta_true[t, 2]),

with each coordinate clamped to the nearest face of `[0, D-1] x [0, H-1] x [0, W-1]` before separable trilinear interpolation. An integer coordinate places full weight on that voxel center. Use the same point `p_e(v, t)` for both temporal endpoints. The backward-causal time interpolation weights for reference frames `t` and `max(t - 1, 0)` are `1 - timing[z]` and `timing[z]`, respectively; at frame `t = 0` both weights add to `1` on frame `0`. Call this echo-specific sampling operator `S_e`. For static `A0 = anat`, `S_e(A0)[v, t]` equals the trilinear sample of `A0` at `p_e(v, t)`.

Define the clean functional echo signal in scanner coordinates as

    F[e, v, t] = S_e(N)[v, t] + (te[e] / 30) * S_e(B)[v, t],

and the full clean scanner echo signal (incorporating warped baseline anatomy and spin-density Jacobian intensity conservation) as

    C[e, v, t] = (S_e(A0)[v, t] - A0[v]) + 100 * ln(J[e, v, t]) + F[e, v, t].

A nominal scanner reading adds scanner-fixed receiver drift and independent centered Gaussian noise with SD `sd[e]`. The drift at `(e, v, t)` is the sum over `j, p` of

    coil[j, v] * drift[p, t] * G[e, j, p],

where `G` has independent standard normal entries fixed throughout the clip. The drift uses integer scanner coordinates and frames with no motion, off-resonance warping, or slice-timing interpolation. Neither returned output (`B` or `N`) includes drift, anatomical warp contrast, or Jacobian modulation. Additional unflagged corruptions in `y` include isolated voxel spikes and transient failures of an entire echo readout at one frame, which may combine attenuation, offset bias, spatial ghosts, and elevated noise. Noise, censoring, readout transients, and navigator glitches affect only the observations.

## Acceptance

All clips must satisfy the interface, integrity, determinism, and strict `L = 2` causality checks. Each returned frame must stay within its calibrated spatial map span: for each component (`B` with `maps[:M]`, `N` with `maps[M:]`), let `U` have its maps as columns flattened in row-major voxel order and `V` contain the returned frames as columns; the largest absolute entry of `V - U @ lstsq(U, V, rcond=None)[0]` must be at most `1e-7` log percent.

Let `eB` and `eN` be the returned fields minus the true fields. `H` denotes all voxel-frame positions `(i, j, z, t)` with no finite reading in any echo at those exact integer indices of `y` (without motion or time remapping); `H` is nonempty in every scored clip. `RMS` denotes the square root of the unweighted mean of squares over all specified entries. The six errors per clip are:

1. **BOLD loss** (`bold`): RMS of `eB` on `H`, in log percent.
2. **Amplitude loss** (`amp`): RMS of `eN` on `H`, in log percent.
3. **Temporal loss** (`temp`): RMS of `(eB[..., t+1] - eB[..., t]) / tr` over every voxel and `t` from `0` through `T - 2`, in log percent per second.
4. **Connectivity loss** (`conn`): RMS of differences between predicted and true BOLD correlation matrices over all 45 unordered distinct region pairs. The hidden evaluation atlas partitions the crop into ten nonempty nearest-center regions by squared Euclidean index distance, with ties going to the first center in atlas order. Region signals are arithmetic voxel means at every reference frame, stored as `float32`. The matrix is Pearson correlation over all `T` frames via `numpy.corrcoef`, with nonfinite entries mapped to `0.0`. Atlas labels are never needed for submission.
5. **Echo loss** (`echo`): RMS of `F_pred - F_true` over every echo, voxel, and frame (including untransmitted positions), where `F_pred` and `F_true` are evaluated through the true warped operators `S_e`, in log percent. This excludes drift, noise, and corruption on both sides.
6. **Peak-frame loss** (`peak`): maximum over all frames `t` (`0 <= t < T`) of the spatial RMS of `eB[..., t]` across all `D * H * W` voxels, in log percent.

Each of 12 acquisition regimes contains 28 clips from two equally sized cohorts (336 clips total). A regime score is the arithmetic mean of its 28 clip errors for each column. A pooled score is the arithmetic mean of the 12 regime scores. Compute means after taking the per-clip RMS values. All comparisons use unrounded values and inclusive ceilings (`<=`), with no tie ranking.

| Scope | BOLD | Amplitude | Temporal | Connectivity | Echo | Peak-frame |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.125 | 0.142 | 0.122 | 0.059 | 0.130 | 0.232 |
| Every regime | 0.150 | 0.184 | 0.146 | 0.072 | 0.160 | 0.296 |

Reward is `1.0` only if all integrity, causality, boundary, invariant, resource, per-regime, and pooled checks pass. Any other outcome earns `0.0`.
