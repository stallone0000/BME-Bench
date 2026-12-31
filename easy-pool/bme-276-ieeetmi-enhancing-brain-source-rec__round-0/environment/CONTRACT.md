# Single-event EEG current imaging

## Interface

Implement both methods below the literal `# EDIT BELOW` lines. Keep each file byte-for-byte intact through the newline of that marker. Both suffixes must change. The worker imports just these two files from a clean directory. Put additional definitions and imports in their editable regions. No other submission files are loaded.

* `EEGforward.condition(self, volume, noise)` in `EEG_forward_model.py` receives the inverse image and the noise calibration. Return features of your choice.
* `SpatialBlock.forward(self, model, features)` in `unet.py` receives the same EEGforward instance and those features. Return a finite CPU floating torch tensor of shape (B,3,16,16,16) with reconstructed currents. The worker calls the provided forward path once per session under torch.no_grad(). It gathers the active sites and evaluates the resulting (B,N,3) array in float64.

Use both stages for reconstruction. Preserve the fixed pipeline, including the supplied inverse, spatial mapping and gather. Do not replace methods at runtime, inspect the caller, access files or other processes, use external data, identify cases, or write to standard output. Diagnostics can use standard error. Use deterministic CPU computations with at most two threads. The full verifier has 600 seconds and submissions should fit within 3 GiB including the worker and grader. No training data or persistent state between sessions is available as part of the interface. Treat each batch independently. A fresh model is constructed per batch in a shared Python process.

## Physical arrays and indexing

All indices start at zero. B is 448 independent snapshots in a session, M is 50–61 retained electrodes, N is 500–650 active sites. The smoke fixture has smaller arbitrary dimensions. Numeric inputs are finite float64 unless explicitly integer. There is no time axis, pre-event window, causal lag or sampling clock. The complete batch is available at once. Return events in input order.

* `model.xyz` is an (N,3) NumPy array of voxel centres in mm in the head frame. Its origin is the head coordinate origin. Axes are right, anterior and superior. Use the coordinates as given, without changes of basis. They specify physical distances on a rotated 14 mm lattice.
* `model.ijk` is an integer (N,3) array of unique grid subscripts in [0,14]. The spatial array origin is the low corner of this lattice. The three storage dimensions follow the supplied index columns. They need not align with head axes. Component order always follows xyz, even when the lattice is rotated. The entry for site i is `volume[b,:,*model.ijk[i]]`. Inactive grid sites and the added high plane at index 15 on each dimension are zero on input and discarded on output. No wrapping, reflection or low-side padding. Every retained site has equal voxel weight.
* `model.fields` is a NumPy array of shape (2,M,N,3). Each slice along the first axis is a lead field. Its coefficients map nA·m of dipole moment to nV. Sensor rows are aligned across all inputs, with unavailable electrodes removed. They have a common fixed reference. No additional referencing, centering or intercept is implicit.
* `volume` is the (B,3,16,16,16) CPU torch tensor produced from noisy voltages by the supplied nominal inverse. Its units are nA·m. `model.forward_matrices[0]["P"]` contains the corresponding (M,N,3) coefficients, in nA·m per nV. The fixed inverse uses the first field. The raw voltage array is internal to the fixed acquisition path.
* `noise` is a (B,M) NumPy array of known positive RMS noise levels in nV, before transient contamination. It excludes calibration bias.

## Signal family

Each snapshot has one extended generator. Its centre is a retained voxel. Magnitude has an isotropic Gaussian profile in physical Euclidean distance with a spatial standard deviation between 10 and 30 mm. Evaluate only on the retained sites. The full map has Frobenius norm between 0.6 and 1.6 nA·m. All its nonzero moments share one signed unit direction, which is free in three dimensions. Locations and directions vary independently across events without anatomical labels. The range of widths represented within a session can shift.

The true lead field L is a session-wide convex combination of the two supplied fields with unknown coefficient. For a map X its clean voltage at m is the sum over sites i and components c of L[m,i,c] X[i,c]. Observed voltages include positive electrode gains shared across the session, with arithmetic mean one. Before mean normalization, log gains lie in [−0.5,0.5]. Independent zero-mean Gaussian noise is added after gain. Noise levels vary by both event and sensor, with a shared relative sensor profile. The mean channel noise scale is approximately 0.05 to 0.5 times the event's clean across-electrode standard deviation. A minority of channels per event may also have isolated signed additive contact transients of order one to several clean standard deviations. Their locations and magnitudes are unknown. No clean labels, gain vector or conductivity coefficient are provided.

## Acceptance

Write X for one true map and Y for the corresponding estimate. The hard bounds for each gathered map are finite components and 0.05 ≤ ‖Y‖F ≤ 4 nA·m. Any invalid map, invalid interface, unchanged starter stage or failed worker gives zero. The task concerns synthetic measurements only.

Let aᵢ = ‖Xᵢ‖₂ and bᵢ = ‖Yᵢ‖₂. Define pᵢ = aᵢ / Σa and qᵢ = bᵢ / Σb. All following errors are lower-is-better and are computed separately per event.

1. **Current** is ‖Y − X‖F / ‖X‖F.
2. **Direction** is Σᵢ pᵢ √max(0, 2 − 2 Xᵢ·Yᵢ / (aᵢ max(bᵢ,10⁻¹²))). Every aᵢ is positive. Reversed orientation counts as a different direction.
3. **Transport** is mean projected transport in mm over the seven directions (1,0,0), (0,1,0), (0,0,1), (1,1,1), (1,1,−1), (1,−1,1), (−1,1,1), each divided by its Euclidean norm. For each unit direction d, sort zᵢ = xyzᵢ·d ascending and apply the same permutation to p and q. Sum |Σᵢ₌₀ᵏ(pᵢ−qᵢ)| (zₖ₊₁−zₖ) over k from 0 through N−2. Equal positions have zero gap, so tie order does not affect the result.
4. **Peak** is |max(b) / max(a) − 1|. Only the maximum value matters, including for ties.
5. **Field** is ‖L(Y − X)‖₂ / ‖LX‖₂ across retained electrodes, using the true clean field before gain or noise.

Average events equally within each session. Average all twelve session means equally for the pooled result. Each session has a fixed acceptance band reflecting its acquisition conditions. Band membership is unavailable to the reconstruction. The same implementation is evaluated everywhere. All five pooled limits and all five limits for every individual session must hold simultaneously. Comparisons use unrounded float64 values with inclusive upper bounds and no tolerance. Reward is 1.0 for passing everything and 0.0 otherwise.

| Scope | Current | Direction | Transport (mm) | Peak | Field |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.247 | 0.0398 | 2.09 | 0.277 | 0.0595 |
| Each band A session (7) | 0.250 | 0.043 | 2.06 | 0.306 | 0.063 |
| Each band B session (5) | 0.340 | 0.054 | 3.36 | 0.350 | 0.082 |
