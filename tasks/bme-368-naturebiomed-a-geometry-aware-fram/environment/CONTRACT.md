# Evoked cortical response reconstruction

## Submission

Implement the following Python function in `/workspace/utils/simulation.py`. Keep all new code in this module. Use only the standard library and installed packages. The grader imports this file directly once in a separate Python process with isolated imports. It calls the function once per independent recording. Each call must depend only on its arguments. Do not read files, use the network, inspect the verifier, share information between cases or modify the runtime. Temporary arrays and deterministic numerical computations are fine. The entire epoch is available. There is no online or causal restriction.

```python
prepare_sim_data(eeg_data, leadfield, xyz, evals, emodes) -> (clean, W, F)
```

All inputs and outputs are native float64 NumPy ndarrays. All indexing starts at zero. All returned values must be finite with absolute value at most 100000. Return exactly three arrays. No output file is read. An unchanged starter, a changed fixed engine, an exception, invalid output or a failed numerical solve earns zero.

## Recording geometry and clock

Scored recordings use C between 40 and 56 electrodes, V = 96 vertices and M = 72 retained modes **per hemisphere**, T = 80 response samples. Infer shapes from the arrays. The smoke check uses smaller artificial arrays only to check wiring.

* `eeg_data` has shape (C, 2T), in microvolts, common average reference. Column j is at (j − T) × 2 ms relative to the event. Columns [0,T) contain background and instrumentation noise with no evoked source. Columns [T,2T) contain the response and interference. No missing samples, extra baseline columns or guard intervals. Electrode order is identical throughout.
* `xyz` has shape (2V, 3), giving native vertex positions in mm. Origin is head center. Positive axes point right, anterior and superior. Rows [0,V) belong to the left surface and [V,2V) to the right. The two folded surfaces have disjoint topology. Position alone does not define the dipole orientation.
* `leadfield` has shape (C, 2V) in microvolts per nA·m. Each column models a positive outward normal dipole at the corresponding vertex, in the same reference as the data. A signed current matrix X produces nominal voltages K X with K = leadfield. Entries of X are dipole moments per vertex in nA·m. No additional vertex area, polarity, trial averaging or unit factors apply. Actual sensor locations may differ slightly from nominal registration.
* `evals` has shape (2, M), left then right, containing ascending surface Laplacian eigenvalues in inverse square mm. Each first value is zero and all others are in (0,1). `emodes` has shape (2, V, M) with corresponding Euclidean-orthonormal columns in the given local vertex order. Use the supplied signs and order. The reference currents lie in this bilateral span.

The target is the full signed response, including the early and late portions of overlapping evoked transients. Expect a small number of spatially distributed cortical patches with smooth intrinsic profiles on scales of roughly one to several vertex spacings. They may have opposite polarities, different latencies, asymmetric biphasic waveforms and systematic timing gradients within a patch. Both hemispheres may participate. Anatomy, depth, recruitment, propagation, contact coverage and noise vary. Background can be correlated across channels, heteroscedastic and time varying. Slow drift and brief large contact disturbances are possible. No artifact flags, patch locations, temporal templates or labels are supplied.

## Reconstruction interface

* `clean` is (C,T), a response estimate in the original sensor coordinates and units, before applying W. Its column j is aligned with input column T+j.
* `W` is (C,C), a left sensor transform, applied identically to the traces and the nominal lead field. It may be rank deficient. A common offset in clean is not automatically removed.
* `F` is (2M,r), with 1 ≤ r ≤ 2M, a covariance factor in standardized modal coordinates, left rows first. It may mix hemispheres. Its scale matters.

Keep `utils/inverse.py` byte-for-byte unchanged. Its fixed `process_evoked_sim` operates with nave = 1 and default settings. To specify the meaning of F precisely, concatenate the spectra, replacing the zero in each hemisphere by its own first positive eigenvalue. For each resulting value l the corresponding row of F is multiplied by sqrt(−ln(l)) to give the physical modal factor R. Let A be the block diagonal matrix of the two mode arrays. The engine returns H = A R Z where Z minimizes

    ||W (K A R Z − clean)||²_F + ||Z||²_F .

This defines the scoring instrument. No particular estimator for its inputs is required. The verifier uses the returned current matrix H directly, without alignment, rescaling, clipping or sign correction. Each recording must satisfy max(abs(H)) ≤ 60 nA·m and ||K H||_F ≤ 1.8 ||eeg_data[:,T:]||_F. Nonfinite H or a single violation fails the entire run.

## Losses and decision

Use Frobenius norms for matrices and Euclidean norms for vectors. Each recording receives five losses. X denotes the noiseless response in the supplied source coordinates. No score includes the baseline. Neither the target nor either lead-field projection is changed to fit the prediction.

1. Signed current error is ||H − X|| / ||X||.
2. Dynamic error is ||Δ(H − X)|| / ||ΔX||. Δ takes adjacent column differences, next minus current, yielding exactly T−1 columns with no padding or wrap.
3. Leakage is ||H[Q,:]|| / ||X||. Q contains vertices whose row norm in X is strictly below 0.09 times the largest row norm in X. Include all tied maxima when evaluating the cutoff. An empty Q gives zero.
4. Scalp error is ||K(H − X)|| / ||K X||, using the supplied nominal K on both sides.
5. Spatiotemporal localization loss compares power maps over consecutive, disjoint 40 ms windows. For B equal to H or X, let P(B)[i,b] be the sum of squared entries in row i over columns [20b,20b+20), divided by max(10^−30, ||B||²) over the **whole** recording. Use b = 0,1,2,3. Set D = P(X) − P(H) and G[i,j] = exp(−||xyz[i] − xyz[j]||² / (2 × 24²)), including cross-hemisphere pairs. The loss is sqrt(max(0, sum over i,b of D[i,b] × (G D)[i,b])).

All reference denominators are nonzero. Each of 12 hidden regimes receives the arithmetic mean of each loss over its 112 recordings. The pooled result is the unweighted mean of those 12 means. Both rows of ceilings apply independently to every column, including the worst regime for each loss. Compare without rounding. Equality passes.

| Maximum | Current | Dynamic | Leakage | Scalp | Localization |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.350 | 0.449 | 0.172 | 0.212 | 0.103 |
| Each regime | 0.433 | 0.526 | 0.192 | 0.255 | 0.128 |

All checks must pass for reward 1.0. Otherwise reward is 0.0. Evaluation uses two CPU cores, single-threaded numerical libraries and no GPU. Allow for the full suite of 1344 recordings and a 600 second verifier timeout. Keep total working memory below 3 GiB. Runtime carries no additional score.
