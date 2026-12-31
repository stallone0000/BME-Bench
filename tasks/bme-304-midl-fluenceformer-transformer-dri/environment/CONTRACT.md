# Nine-field fluence recovery

## Execution

Implement `recover(A, dose, valid, ptv, organ, angles, nominal, drafts, aperture)` in `/workspace/predict_save.py`. You may replace its legacy helper and add Python modules in that directory. The evaluator loads this module once in a fresh Python 3 CPU process using isolated mode with /workspace appended to the search path. It calls recover once per independent case. Use only the supplied inputs, frozen model and local numerical libraries. All information for one case is simultaneous. There is no time axis, history, case identifier, cross-case calibration or feedback. No persistent state inferred from other cases, test access, process inspection, external services, verifier changes or standalone output files. Leave predict.py, network.py, losses.py and field.f32 byte-identical. A separate process uses these files for the initial estimate and scoring. The starter returns the nominal stack. Smoke success tests the interface only.

The full verification budget is 600 seconds for 144 cases on two CPU cores. Keep total working memory within 3 GiB. No GPU, training data or downloads are required. Supply repeatable outputs. Invalid output, an exception, a timeout or a failed check scores zero. A complete pass scores one.

## Coordinates and units

All indices start at zero. Arrays are NumPy float64 except Boolean masks. Flatten and reshape in C order. Patient arrays have shape (12,32,32) indexed by (z,y,x). Voxel centres in mm are 5 times (x−15.5, y−15.5, z−5.5) in Cartesian order. Positive x points right in the displayed axial plane, positive y down and positive z along increasing slice. Isocentre is the origin. Each beam array has shape (9,12,16), indexed by (b,z,u). The longitudinal coordinate is identical to the patient grid. Lateral centres are 5(u−7.5) mm. Each beamlet has area 25 mm².

`angles` has shape (9,) and contains ordered gantry degrees in [0,360). Angles need not be sorted. At angle θ the incident direction in the axial plane is (−sin θ, cos θ) and increasing u follows (cos θ, sin θ). A lateral reflection sends u to 15−u without changing z. Output beam b always means angles[b], including across the angular wrap. There is no permutation, shift, interpolation or best-match correction after submission.

Fluence uses a common phantom monitor-unit density scale, dose uses fractions of the prescribed mean target dose. A value of 1 in dose is 100% prescription. These scales are fixed across cases. The hidden delivered field stack F has mean recalculated target dose 1. This is a simplified research model of coplanar fields with spatial attenuation and finite spot width. No patient treatment use.

* `A` is a float64 SciPy CSR matrix of shape (12288,1728). The exact dose for any field stack X is (A @ X.ravel()).reshape(12,32,32). It incorporates beam geometry, relative tissue density, depth, beamlet response and all unit factors. The domain ends at the supplied grid. Outside contributions are zero. No additional padding, voxel weights, beam weights or area factors enter this product.
* `dose` is the sampled prior for the summed dose. Only `valid` voxels are observations. Unobserved entries contain zero. Observed zeros are legitimate. The prior has short-range correlated and independent errors on the order of one to a few percent of prescription, occasional large local failures and clipping at zero. It is never the scoring reference.
* `ptv` and `organ` are disjoint nonempty masks for the target and the union of avoidance structures. Both can include unobserved voxels.
* `nominal` is a nonnegative coarse estimate in output order and units. The frozen predictor takes beam projections of tissue density, target and sampled dose with angle channels. Its spatial and integrated errors can be systematic. It does not know the patient-specific modulation or beam preferences.
* `aperture` is a dimensionless, ordered soft opening fraction in [0,1] from target projection with penumbra. Zero means closed in the reference. Local fluence also depends on modulation. Opening fraction alone provides no absolute intensity calibration.
* `drafts` holds one corrupted view per true beam in unknown bijective order. Each view may independently have reversed u. No other resampling, shift or rotation is present. Within each view the positive gain can differ by tens of percent and vary spatially with a planar trend in log gain. Expect both relative errors of order ten percent and additive errors of order hundredths of a fluence unit, occasional impulsive contamination and clipping below zero. NaNs identify missing readings, including lost detector columns. Only this input can contain NaNs. The assignment and calibration are latent. No labels or tie-breaking decisions are graded.

Return a plain NumPy ndarray of native float32 or float64, shape (9,12,16), finite with every value in [0,4] inclusive. No postprocessing or tolerance is applied to this bound.

## Scoring

Let X be the submission, R = X − F, D and T the doses from X and F respectively. Accumulate in float64. Compute each error per case.

1. Field error is sqrt(sum R² / sum F²) over all beamlets.
2. Gradient error is V(R)/V(F). V sums absolute first forward differences over both u and z and all beams, once per in-grid neighbouring pair. No wrapping, padding, beam-axis differences or normalisation by edge count.
3. Structure error is 1 minus the mean of nine correlations. For each beam flatten X and F separately and subtract each map's own mean, giving p and q. Correlation equals (p·q)/(sqrt((p·p)(q·q) + 1e−8) + 1e−8).
4. Energy error is the mean over beams of |E(R_b)|/E(F_b), with E equal to 25 times the sum of the map. Every reference beam has positive energy.
5. Dose error is sqrt(mean((D−T)²)) over voxels with T strictly positive, including unobserved ones.
6. Target distribution error is mean(abs(sort(D[ptv]) − sort(T[ptv]))), with independent ascending sorts and all repeated values retained.

The pooled lock uses the arithmetic mean over all cases. The regime lock uses the largest of 12 arithmetic means, each over 12 distinct cases in one physical regime. Both locks apply separately to each error. The regimes vary pelvic geometry, tissue heterogeneity, organ priorities, angular deviations, modulation and measurement quality. All limits are inclusive, compared without rounding.

| Error | Pooled ceiling | Each regime ceiling |
|---|---:|---:|
| Field | 0.057 | 0.062 |
| Gradient | 0.175 | 0.180 |
| Structure | 0.00192 | 0.00225 |
| Energy | 0.0215 | 0.0272 |
| Dose | 0.00625 | 0.00705 |
| Target distribution | 0.00337 | 0.00375 |

Every case must also meet the following dose-volume safety bound. The larger of the absolute target D95 error and absolute organ D2 error must be at most 0.021 in prescription units. D95 is the 0.05 quantile within ptv. D2 is the 0.98 quantile within organ. In each mask and for each volume separately, sort the n values ascending and linearly interpolate at zero-based index (n−1)q between floor and ceiling, using the entry itself for integer indices. Take absolute differences between the resulting quantiles of D and T. These phantom limits are benchmark criteria only.
