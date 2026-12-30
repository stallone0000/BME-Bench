# Masked multi-echo volume reconstruction

## Entry point and boundaries

Edit `volume.py` starting at the line `    def forward_decoder(self, y, packet):`. Retain that signature, all bytes before that line, and the full contents of `windows.py` and `run.py`. The verifier checks these three fixed regions and rejects an unchanged volume module. Put additional imports inside the method or in new local files. The supplied runner invokes the module once per clip, without gradient recording. Each result must depend only on that clip. Use deterministic CPU computation. Do not modify the inputs, intercept the runner, inspect other files for answers, change module bindings or implement a separate executable. All 480 clips share a 600 s verifier budget, including data preparation and scoring. Stay below 3 GiB total memory. There is no speed score.

Inputs to the method are a CPU float64 tensor `y[E,D,H,W,T]` and a dictionary of NumPy arrays. All indexing is zero based. E = 3. The first three image indices follow the supplied map axes in order, with positive direction toward increasing index, voxel centers at integers and spacing 2 mm in each direction. The third axis is the slice axis. The voxel at (0,0,0) is the origin of this aligned crop. D,H,W are even, 4 through 12. T is 8 through 48. Time is last. The clip is available in full, with no causal restriction or data outside it.

Return a finite CPU torch.float64 tensor of shape `[2,D/2,H/2,W/2,T,8]`. Its first grid is the BOLD contribution B at a 30 ms echo. Its second is the echo-independent log-amplitude change N. Both are in log percent (100 times natural log signal ratio), in the reference anatomy at the reference clock, free of scanner drift. Patch (i,j,k,t), channel 4a+2b+c represents voxel (2i+a,2j+b,2k+c,t) for a,b,c in {0,1}. The fixed module expands these patches to `[2,D,H,W,T]`. The runner alone handles files.

## Packet contents

Floating arrays use float64. Integer arrays use int64. Scalars have shape (). Every entry is finite except missing observations.

| Key | Shape | Meaning |
|---|---|---|
| shape | 4 | D,H,W,T, integers |
| tokens | E,L,32,8 | Encoded patches, already restored to y by the module |
| shift | E,4 | Integer window offsets, also handled by the module |
| te | E | Echo times in ms, increasing, 8 to 55 |
| tr | () | Frame period in seconds, 0.7 to 1.1 |
| timing | W | Acquisition fraction of a frame for each scanner slice, in [0,1) |
| delta | T,3 | Scanner-to-reference translations in voxels, magnitude per component at most 2 |
| maps | K,D,H,W | Calibrated spatial modes in log percent per unit coefficient |
| split | () | Integer M with 0 < M < K, first M modes for B and remaining modes for N |
| design | K,T,Q | Mode-specific time regressors including their scales |
| amp, tau | K each | Residual coefficient SD and correlation time in seconds, both positive |
| coil | J,D,H,W | Scanner-fixed receiver patterns |
| drift | P,T | Receiver drift terms with scale in log percent |
| sd | E | Positive nominal measurement noise SD in log percent |

K is at most 16. J, P and Q each range from 1 to 6. At each voxel and time y contains the transmitted reading or NaN. All eight channels of a masked patch are absent together. Coverage varies with signal redundancy in local spatial and temporal neighborhoods. Masks may differ between echoes. Complete frame gaps and spatially contiguous gaps occur. No positive minimum coverage applies to any individual voxel, slice, echo or frame.

For clarity, the packet layout pads the four patch-grid axes on their high ends to multiples of (2,2,2,4), rolls by minus the echo's shift, and splits into non-overlapping windows of that size. L is the product of window counts. Windows and their internal coordinates are both flattened in row-major order with time fastest. The roll is cyclic on the padded grid only for packing. Padding is unavailable and discarded after inverse roll. No physical boundary is periodic.

## Signal and acquisition

At each frame B and N are linear combinations of their respective spatial maps. Each mode has one coefficient per reference frame. Modes are independent, with zero ensemble mean. For mode k, the time course consists of the supplied design columns times independent standard normal amplitudes, plus an independent centered Gaussian fluctuation. For frame indices i,j the fluctuation covariance is

    amp[k]^2 * (exp(-0.5 * ((i-j)*tr/tau[k])^2) + 0.0001 * I[i=j]).

The design reflects task responses or physiological modulation. A clip need not have zero temporal mean. The amplitudes and fluctuations are unknown. No map normalization or temporal standardization is implicit.

Reference frame t is centered at time t times tr. All echoes for scanner slice z in frame t share the sampling time (t + timing[z]) times tr. The only effect of echo time on the clean signal is its contrast scale. At scanner voxel v=(i,j,z) the reference point is v + delta[t]. Use this same point for both temporal endpoints. Spatial values at that point are trilinear, with each coordinate clamped to the nearest face of the voxel-center box before interpolation. An integer coordinate has full weight on that center. The time interpolation weights for frames t and min(t+1,T-1) are 1-timing[z] and timing[z], respectively. At the last frame their weights add. Call this sampling operator S.

The clean echo signal in scanner coordinates is

    C[e,v,t] = S(N)[v,t] + te[e]/30 * S(B)[v,t].

A nominal reading adds receiver drift and independent centered Gaussian noise with SD sd[e]. The drift at that reading is the sum over j,p of

    coil[j,v] * drift[p,t] * G[e,j,p],

where G has independent standard normal entries fixed throughout the clip. The drift uses integer scanner frames with no anatomical displacement or timing interpolation. Neither output includes this drift. Additional unflagged corruption includes isolated spikes and transient failures of an entire echo readout at one frame. Such failures can combine attenuation, bias, elevated noise and spatial ghosts. Their locations and realizations are unknown. Noise, censoring and these artifacts affect the observations only.

## Acceptance

All clips must meet the interface. Each returned frame must stay within its calibrated map span. For each component let U have its maps as columns flattened in row-major voxel order, and V contain the returned frames as columns. The largest absolute entry of V minus its Euclidean least-squares projection onto U must be at most 1e-7 log percent (`numpy.linalg.lstsq` with rcond=None). No unsupported spatial activation is allowed beyond that tolerance.

Let eB and eN be the output fields minus the true fields. H denotes all voxel-frame positions with no finite reading in any echo at the same integer indices of y, without motion or time remapping. H is nonempty in every scored clip. RMS means square root of the unweighted mean of squares over all specified entries. The five errors per clip are

1. BOLD loss is RMS of eB on H, in log percent.
2. Amplitude loss is RMS of eN on H, in log percent.
3. Temporal loss is RMS of (eB[...,t+1] - eB[...,t]) / tr over every voxel and t from 0 through T-2, in log percent per second.
4. Connectivity loss is RMS of differences between predicted and true BOLD correlation matrices over all 45 unordered distinct region pairs. The hidden evaluation atlas partitions the crop into ten nonempty nearest-center regions by squared Euclidean index distance, with ties going to the first center in atlas order. Region signals are arithmetic voxel means at every reference frame, stored as float32. The matrix is Pearson correlation over all T frames, computed by NumPy corrcoef. Nonfinite correlations from constant rows count as zero. Atlas labels are never needed for submission.
5. Echo loss is RMS of C computed from the returned fields minus true C over every echo, voxel and frame including untransmitted positions, in log percent. This excludes drift, noise and corruption on both sides.

Each of 12 acquisition regimes contains 40 clips from two equally sized cohorts. The regime score is the arithmetic mean of its clip errors for each column. The pooled score is the arithmetic mean of the 12 regime scores. Compute means after taking the individual RMS values. All comparisons use unrounded values, inclusive ceilings, with no tie ranking.

| Scope | BOLD | Amplitude | Temporal | Connectivity | Echo |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.152 | 0.190 | 0.127 | 0.074 | 0.177 |
| Every regime | 0.178 | 0.229 | 0.146 | 0.087 | 0.206 |

Reward is 1.0 only if all checks and all ceilings pass. Any other outcome earns 0.0.
