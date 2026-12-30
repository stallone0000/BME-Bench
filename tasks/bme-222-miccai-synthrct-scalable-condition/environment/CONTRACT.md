# Respiratory motion reconstruction

This is a synthetic research benchmark. Each call describes one small 3-D thoracic phantom with a planning CT, eight calibration states and five requested states. Reconstruct the five stationary velocity fields. The renderer and evaluator operate independently on each requested state. There is no target CT at input.

## Integration boundary

Work in `/workspace`. Implement `Decoder.calibrate` and `Decoder.predict` in `fusion.py`. You may change `residual`, add imports, methods and helper modules, and keep per-case information on the instance. Preserve the original class, its no-argument construction and its two paired-slab methods. The file from the line starting with four spaces and `def _build_svf_canvas` through EOF, plus all bytes of `pipeline.py` and `transform.py`, are checked unchanged. Use the supplied assembly and its merged values in your reconstruction. Do not substitute entry points, patch the runner, change protected behavior at runtime, read test files, or exchange information between cases. Only the decoder is called. A separate script will have no effect.

Evaluation runs `pipeline.decode(scan)` from the workspace in a persistent Python process with a new decoder per case. Input arrays are read-only by convention. The call runs under `torch.no_grad()`. Keep stdout free for binary transport. Return finite NumPy float32 arrays of the specified shapes. Use deterministic CPU computation within two threads, 3 GiB combined working memory and the 600 s verifier timeout for the whole suite. Avoid downloads and external services.

## Spatial and state conventions

Integer triples (d,h,w) denote voxel centres. Origin is the centre at index (0,0,0). Increasing axes are inferior, posterior and patient left, in that order. Coordinates in mm are index times the corresponding positive spacing. All arrays share these axes and handedness. A vector always has components in that same order. All states refer to the same planning grid.

The field describes a **pullback**. For a requested image position p the sampled planning position is p plus the displacement there. Velocity is in mm per unit of integration time, with duration one. Displacements are in mm. Use the supplied `pipeline.render` as the numerical definition. It converts velocity to voxel units by component, uses the full unpadded domain with seven integration steps, and returns physical displacement and sampled HU. All field and intensity samples are trilinear with centres at integers, aligned corners and nearest-border extension along each out-of-bounds axis. No intensity clipping, mass correction or inverse mapping is applied.

The three entries of a state code are signed dimensionless coefficients of three subject-specific spatial velocity modes. Each true velocity is the linear combination specified by that row, with no intercept. The modes may vary between patients. The same row describes every slab for a state. Rows are complete states with no time increment between them. There is no causal window, temporal padding or assumed phase pairing between arrays. All eight measurements are available simultaneously. Preserve query order including any equal entries.

## Input dictionary

All values are NumPy float32. Let T=8, Q=5, S be slab count, L even slab depth, K=L/2, and D,H,W the true CT shape. Dimensions in the evaluation fit S=2…6, L=8…20, H,W=8…48, with L < D ≤ L+(S−1)K and D > L+(S−2)K. Spacings are in [1,4] mm. Work from shapes and metadata.

| Key | Shape | Meaning |
|---|---|---|
| ct | D,H,W | Planning intensity in Hounsfield units |
| lung | D,H,W | Soft lung compartment fraction in [0,1], on the planning grid |
| spacing | 3 | mm per voxel |
| code | T,3 | Full column rank calibration design |
| query | Q,3 | Requested states in the identical basis |
| raw | S,T,3,L,H,W | Local velocity measurements, mm per unit time |
| nav | T,3,D,H,W | Noisy integrated pullback displacements at instrumented integer locations |
| valid | T,D,H,W | Exactly 1 where all three navigator channels are present, 0 elsewhere |

Slab s starts at d=sK (zero-based). Local index j refers to d=sK+j. All positions past D−1 are zero-filled at input and have no physical meaning. Only the high end of the last slab can be padded. Missing navigator values are filled with zero. A valid zero is a measurement.

True fields vary smoothly within compartments. The lung fraction describes a transition across which motion can vary rapidly. Excursion, asymmetry, lag, shear, and motion through the diaphragm region vary across subjects. Local observations have additive spatial drift of total polynomial degree at most two in the three coordinates, with separate coefficients per slab, calibration row and component. This includes offsets and mixed terms. They also have zero-centred scatter that increases near axial crop faces and localized, spatially coherent errors. Overlapping observations share the underlying true velocity. Navigators are sparse, independently sampled by state and location, with smaller typical scatter and occasional gross vector errors. They measure endpoints of the full field, including motion across slab boundaries. Neither source is an exact constraint. The quality limits below apply to reconstructions, with no required fit to individual noisy samples.

## Decoder calls

1. `calibrate(scan)` returns corrected calibration velocities of shape S,T,3,L,H,W in the original units and frame. Padded output must be finite. Values there are discarded after pair processing.
2. For each consecutive pair in order the engine invokes `residual(canvas)`. The input is a CPU float32 tensor T,7,L+K,H,W. Channels 0…2 and 3…5 hold left and right calibrated fields at local offsets 0 and K with zero elsewhere. Channel 6 repeats the aligned planning CT, padded with zero HU beyond the high end. Return a finite CPU float32 tensor T,3,L+K,H,W in velocity units. Only its half-open axial interval [K,L) contributes. This is an additive adjustment to the arithmetic mean on that intersection. Zero adjustment is allowed. The outer K slices on each end of the padded stack come from the respective outer slab. Intersections are disjoint. The result is cropped at D.
3. `predict(merged, ct, lung, code, query, spacing)` receives this T,3,D,H,W calibrated array in mm per unit time and the named input arrays. Return Q,3,D,H,W velocities in the same units. The verifier renders the returned velocities itself.

## Binary grading

There are twelve regimes with two independent phantoms each. Each phantom has five hidden true velocities and 75 distinct integer landmarks sampled uniformly without replacement from `lung > 0.5` and shared across requested states. The reference renderer uses the same conventions as the submitted renderer. Denote the prediction minus truth displacement by e, the predicted and true repeat images by I and I₀, and the fixed scoring support by M = {planning CT > −900 HU}. Comparisons use unrounded values.

Define J as the determinant of the 3×3 identity plus the physical spatial derivative of displacement. Entry (a,b) of that derivative is the difference in component a along axis b divided by the centre separation in mm. Use nearest neighbours on both sides for centred differences in the interior, one adjacent sample and the current value for one-sided first differences at each face. J₀ uses the same convention for the truth. No border is omitted.

All four errors are root mean squares over all five requested rows and the stated spatial samples with equal weight. For a vector, square its Euclidean norm, without division by the number of components.

| Error | Quantity inside RMS | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Landmark (mm) | e on the 75 points | 0.0695 | 0.0845 |
| CT (HU) | I − I₀ on M | 5.8 | 7.12 |
| Log volume | natural log J − natural log J₀ on M | 0.00855 | 0.0108 |
| Transition (mm) | e(d,h,w) − e(d−1,h,w) for every positive multiple d of K below D, all h,w | 0.019 | 0.02747 |

For each metric take the arithmetic mean of the two phantom RMS values within a regime, then the arithmetic mean of the twelve regime values for the pooled score. Both columns are inclusive. No rank ordering or tie break is used. All predicted velocity components must have absolute value ≤40 mm per unit time and every evaluated voxel must satisfy 0 < J < 4. These are benchmark safeguards. No pooling applies to these bounds. A valid execution satisfying every check receives 1.0. Any failure receives 0.0.
