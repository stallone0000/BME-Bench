# Evoked EEG imaging in the presence of intermittent neural activity

## Interface

Implement both methods below the literal `# EDIT BELOW` lines. Keep each file byte-for-byte intact through the newline of that marker. Use regular UTF-8 Python files. Keep the original classes and signatures and change both method bodies. Empty bodies, pass, ellipsis, a bare return and direct returns of input arguments are invalid. Do not redefine existing operators or classes. Keep the geometry, fields and noise calibration unchanged. The worker imports just these two files from a clean directory. Put additional definitions and imports in their editable regions. No other submission files are loaded.

* `EEGforward.condition(self, volume, noise)` in `EEG_forward_model.py` receives the inverse image and the noise calibration. Return features of your choice.
* `SpatialBlock.forward(self, model, features)` in `unet.py` receives the same EEGforward instance and those features. Return a finite CPU floating torch tensor of shape (B,3,16,16,16) with reconstructed currents. The worker calls the provided forward path once per session under torch.no_grad(). It gathers the active sites and evaluates the resulting (B,N,3) array in float64.

Use both stages for reconstruction. Each must run exactly once on its intended inputs. The feature object passed to the spatial stage must be the conditioning result itself. Returning unchanged volume or noise, even as copies, or a tuple, list or dictionary containing only such entries or no entries is invalid. Returning a spatial tensor identical to a tensor received as features is invalid. Preserve the fixed pipeline, including the supplied inverse, spatial mapping and gather. Do not replace methods at runtime, inspect the caller, access files or other processes, use external data, identify cases, or write to standard output. Diagnostics can use standard error. Use deterministic CPU computations with at most two threads. Verification has a 600 s outer budget, a 560 s grader timeout and a 510 s wall timeout for the entire worker including import and repeat. The sum of grader and worker peak resident sizes must be at most 3072 MiB (sum rounded to two decimals). The container has two CPUs, 4096 MiB RAM and no GPU. The first recording is run again after the other seven. Its gathered output must agree to a maximum absolute component difference of 10⁻⁷ nA·m or less. No training data or persistent state between sessions is available as part of the interface. Treat each batch independently. A fresh model is constructed per batch in a shared Python process.

## Physical arrays and indexing

All indices start at zero. B is 640 ordered snapshots in a session, M is 50–61 retained electrodes, N is 500–650 active sites. The smoke fixture has smaller arbitrary dimensions. Numeric inputs are finite float64 unless explicitly integer. Each row is a single event at one response latency. Row order tracks acquisition, with no within-event trace or auxiliary baseline. The complete batch is available at once. Return events in input order.

* `model.xyz` is an (N,3) NumPy array of voxel centres in mm in the head frame. Its origin is the head coordinate origin. Axes are right, anterior and superior. Use the coordinates as given, without changes of basis. They specify physical distances on a rotated 14 mm lattice.
* `model.ijk` is an integer (N,3) array of unique grid subscripts in [0,14]. The spatial array origin is the low corner of this lattice. The three storage dimensions follow the supplied index columns. They need not align with head axes. Component order always follows xyz, even when the lattice is rotated. The entry for site i is `volume[b,:,*model.ijk[i]]`. Inactive grid sites and the added high plane at index 15 on each dimension are zero on input and discarded on output. No wrapping, reflection or low-side padding. Every retained site has equal voxel weight.
* `model.fields` is a NumPy array of shape (2,M,N,3). Each slice along the first axis is a lead field. Its coefficients map nA·m of dipole moment to nV. Sensor rows are aligned across all inputs, with unavailable electrodes removed. They have a common fixed reference. No additional referencing, centering or intercept is implicit.
* `volume` is the (B,3,16,16,16) CPU torch tensor produced from noisy voltages by the supplied nominal inverse. Its units are nA·m. `model.forward_matrices[0]["P"]` contains the corresponding (M,N,3) coefficients, in nA·m per nV. The fixed inverse uses the first field. The raw voltage array is internal to the fixed acquisition path.
* `noise` is a (B,M) NumPy array of known positive RMS noise levels in nV, before transient contamination. It excludes background activity, coherent interference and calibration bias.

## Signal family

Each session consists of 20 consecutive, non-overlapping stimulation trains of 32 events. Event t belongs to train floor(t/32). One target generator is present at every event. A second, non-target neural generator is intermittent. Both act before amplification and see the same lead field.

The target is an extended generator. Its centre is a retained voxel. Magnitude has an isotropic Gaussian profile in physical Euclidean distance with a spatial standard deviation between 10 and 30 mm. Evaluate only on the retained sites. The full map has Frobenius norm between 0.6 and 1.6 nA·m. All its nonzero moments share one signed unit direction, which is free in three dimensions. Each site is a target centre once, plus one extra occurrence for each member of a uniformly chosen subset of B−N distinct sites. Shuffle all B occurrences together. Signed directions are independent and uniform on the sphere. Widths and norms are independently shuffled stratified uniform samples (one random draw per equal interval). The width range depends on the acquisition cohort.

For event t, centre j, width w, unit direction d and norm A, set hᵢ = exp(−‖xyzᵢ − xyzⱼ‖²/(2w²)) and Xᵢ = A hᵢ d / ‖h‖₂. The only target is X. The session field is L = (1−λ) fields[0] + λ fields[1] with unknown fixed λ in [0,1]. Define Vₘ = Σᵢ꜀ L[m,i,c] X[i,c] and s as the population standard deviation of V over retained electrodes. All electrode standard deviations in this contract use population normalization. Both the injected background strength and noise calibration are relative to the target-only s.

Each train has its own fixed background centre, width and signed unit direction. Choose the 20 centres uniformly without replacement from all sites, independently of the target sequence. Draw independent uniform directions on the sphere and shuffled stratified uniform widths in [12,26] mm over trains. Form a map Z by the same Gaussian formula with norm 1 nA·m. Within that train define H = LZ / std(LZ), without subtracting a mean from the numerator. H can overlap the target field. For each train choose 20 burst positions uniformly without replacement. At those positions β has independent equiprobable signs and magnitudes drawn as shuffled stratified uniform samples in [1.1,1.9] within that train. The other 12 positions are quiet with β = 0. Quiet refers only to this background. The background contribution s β H must be excluded from the reconstruction. Neither the burst labels nor the background maps are supplied.

The fixed inverse receives the following measurement in nV.

    measured[m] = g[m] (V[m] + s β H[m] + s R u) + s C v k[m] + noise[t,m] e[m] + fault[m]

* One unmarked reconnection splits the recording after 256, 288, 320, 352 or 384 events. Before and after it the gain vector g and pickup pattern k are independently drawn and constant within each segment. Electrode order, L and the relative noise profile remain unchanged.
* For each segment, raw log gains are independent uniform in [−G,G]. Exponentiate then divide by the arithmetic mean. The cable pattern is a vector of independent standard normals across retained channels, demeaned and divided by its population standard deviation.
* At each event u, v and all e[m] are fresh independent standard normals. The reference disturbance precedes amplification. Cable pickup is additive after amplification. R and C are their respective scale factors. The independent noise calibration is s times a shuffled stratified uniform event fraction times a fixed channel profile. Profile log values are independently uniform in [−0.44,0.44] before exponentiation and arithmetic mean normalization.
* With the event regime’s fault probability, choose one to four distinct channels uniformly (uniform count). Each gets a separate random sign times s times a uniform magnitude in [1.5,6]. Other fault entries are zero.
* Retained electrodes are a uniformly selected subset of a 61-electrode array in original relative order. The eight sessions span two anatomical geometries, each used four times. G is in [0.35,0.5]. The target width interval is fixed within a session. Session parameters, segmentation, regime membership, true maps and interference realizations are withheld. Inputs include only the arrays and fixed operators described above.

Four unmarked acquisition regimes occur within **every** train. Assign five bursts and three quiet events to each regime by independent uniform random partitions of the burst and quiet positions in that train. Each regime has its own R, C, contact fault probability and noise fraction interval. Stratify the fractions separately across the 160 events of each regime within a session. The channel profile, segment gains and pickup pattern do not change with these regime labels.

* Reference emphasizes pre-amplifier fluctuations with R = 1.30, C = 0.65, fault probability 0.35 and fractions in [0.12,0.28].
* Pickup emphasizes cable interference with R = 0.70, C = 1.30, fault probability 0.45 and fractions in [0.15,0.30].
* Contact emphasizes electrode faults with R = 0.75, C = 0.80, fault probability 0.80 and fractions in [0.15,0.29].
* Noise emphasizes independent sensor noise with R = 0.60, C = 0.70, fault probability 0.40 and fractions in [0.24,0.39].

## Acceptance

Write X for one true map and Y for the corresponding estimate. The hard bounds for each gathered map are finite components and 0.05 ≤ ‖Y‖F ≤ 4 nA·m. Any invalid map, invalid interface, unchanged starter stage or failed worker gives zero. The task concerns synthetic measurements only.

Let aᵢ = ‖Xᵢ‖₂ and bᵢ = ‖Yᵢ‖₂. Define pᵢ = aᵢ / Σa and qᵢ = bᵢ / Σb. All following errors are lower-is-better and are computed separately per event.

1. **Current** is ‖Y − X‖F / ‖X‖F.
2. **Quiet** is ‖L(Y − X)‖₂ / ‖LX‖₂ across retained electrodes, averaged only on the 240 events with β = 0. This measures loss of clean evoked signal when the background is absent.
3. **Transport** is mean projected transport in mm over the seven directions (1,0,0), (0,1,0), (0,0,1), (1,1,1), (1,1,−1), (1,−1,1), (−1,1,1), each divided by its Euclidean norm. For each unit direction d, sort zᵢ = xyzᵢ·d ascending and apply the same permutation to p and q. Sum |Σᵢ₌₀ᵏ(pᵢ−qᵢ)| (zₖ₊₁−zₖ) over k from 0 through N−2. Equal positions have zero gap, so tie order does not affect the result.
4. **Peak** is |max(b) / max(a) − 1|. Only the maximum value matters, including for ties.
5. **Burst** is ‖L(Y − X)‖₂ / ‖LX‖₂ averaged only on the 400 events with β ≠ 0. Both field errors use the true evoked signal before amplification, background activity, interference or noise.

Compute each regime score by averaging equally over eligible events of that regime in each session, then equally across the eight sessions. Each session contributes 160 events per regime for Current, Transport and Peak, 60 for Quiet and 100 for Burst. For the pooled score average all eligible events within each session regardless of regime, then average the eight session means equally. Apply all five ceilings to each regime mean and to the pooled mean. No averaging of passes or compensation between axes is allowed. All comparisons use unrounded float64 metric values with inclusive upper bounds and no tolerance. Reward is 1.0 for passing all checks and 0.0 otherwise.

| Scope | Current | Quiet | Transport (mm) | Peak | Burst |
|---|---:|---:|---:|---:|---:|
| Reference | 0.46158 | 0.11667 | 4.4773 | 0.38035 | 0.20373 |
| Pickup | 0.47028 | 0.11772 | 4.5382 | 0.3732 | 0.20743 |
| Contact | 0.47642 | 0.11626 | 4.6446 | 0.38508 | 0.2101 |
| Noise | 0.53988 | 0.14808 | 5.4751 | 0.38268 | 0.23575 |
| Pooled | 0.47808 | 0.12239 | 4.6958 | 0.37333 | 0.21037 |
