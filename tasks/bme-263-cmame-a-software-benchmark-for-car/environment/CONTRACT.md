# Two-layer ventricular material test

## Submission

Work in the two supplied Python modules. In each, preserve every byte before the indicated method's `    def` line, including whitespace. Keep that line's indentation, name and signature. Replace the body and add any helpers or imports below it. Each source must be a regular file of at most 524288 bytes. Only these two files are imported in a fresh Python 3 process per batch. No external data, subprocesses, file access by submitted code, network, system inspection or output to stdout. Use deterministic CPU computation with two threads. NumPy and SciPy are available. Treat arguments as read-only.

For one batch the verifier makes the following calls.

* `m = kinematics()` then `p = m.identify(grad, rate, fraction, dt, observed)` for the measured beat.
* `m.material(grad2, rate2).response(p, fraction, dt)` for a separate test. This method must also work for arbitrary admissible parameters without access to the measured beat.

The latter returns the **noise-free** stress, including the full response on frames where a load channel might have been unavailable in the first test. Both return values must be finite native NumPy float64 arrays. The batch budget for the two calls together including startup is 90 seconds. The complete verifier including 12 batches has a 600 second limit. Keep peak total use below 3 GiB. The supplied eight-frame smoke input exercises only interface shapes.

## Geometry, clock and observations

An independent coupon occupies each batch row. Within a coupon both plies are subject to the same spatially uniform deformation gradient. Index 0 is circumferential x, 1 meridional y, 2 transmural z. Coordinates are right-handed Cartesian in the reference configuration. All input arrays are float64. There are 160 coupons per batch. The measured beat has 200 frames. The separate test has 160 frames. Methods must use the actual array dimensions.

* `grad, rate` each have shape (B,T,3,3). They are the imposed displacement gradient and its instantaneous time derivative in 1/s. Row i, column j differentiates displacement component i with respect to reference position j. F = I + grad. Kinematics are exact. Loading combines biaxial stretches and shear with F upper triangular, nonzero off-diagonal entry allowed only at xy. In-plane diagonals lie in [0.9,1.12], absolute shear at most 0.11. Fzz is positive and det F = 1. The supplied rate already includes thickness motion.
* `dt` is 0.005 seconds. Frame i, zero based, is at (i+1)dt, right endpoint. Both histories start independently at t=0 with zero active stress. There is no history padding, extrapolation, wraparound or temporal averaging. All other properties are constant within a coupon. Use the entire measured record, including future frames relative to any given measurement. There is no online restriction.
* `fraction` has shape (B,) and is the known reference thickness fraction of ply 0 in [0.35,0.65]. Ply 1 occupies the remainder.
* `observed` has shape (B,T,3), with channels xx, yy, xy of the second Piola–Kirchhoff stress in kPa. The shear channel is the tensor entry, with no engineering factor. No channel rotation, lag, gain or cross-talk is applied. A NaN denotes a missing scalar, with no clock reset or change to physical evolution. Finite samples may be corrupted. The `response` result has these same axes and units for its own input history.

The instrument adds unknown channel offsets, wandering zeros with time-varying noise intensity, occasional persistent zero shifts, readout noise and transient gross errors. Missingness includes scattered losses and contiguous outages. Indicative scales range from hundredths to a few tenths of a kPa for routine sample-to-sample zero variation and several kPa for offsets and disturbances. There is no guaranteed clean phase, channel or marker for a slip. There is no common calibration shared between coupons. Hidden batches vary the load trajectory, tissue population and interference. No true parameter, corruption label or second stress trace is available for identification.

## Admissible tissue

Return `p` of shape (B,9). Each row uses the following order and inclusive bounds. The ply labels are fixed by angle sign. No permutation, angular wrap or tie resolution is performed.

| Columns | Meaning | Limits |
|---|---|---|
|0,1|fiber angles in degrees from +x toward +y|[-65,-25], [25,65]|
|2,3|passive multipliers|[0.25,6] each|
|4,5|contractility in kPa|[60,260] each|
|6,7|time shifts in ms|[-26,26] each|
|8|common viscosity in kPa s|[0.03,0.24]|

Within each pair the first value is ply 0. The reference fiber f has unit length in the xy plane at its specified angle. The sheet is f cross (+z). Stress is the reference thickness average of the two plies. There are no other applied stress terms or unknown hydrostatic reactions in this controlled material test.

The constitutive definitions below fix the target observable, independent of how identification is performed.

* In each ply the elastic second Piola stress is twice the derivative of `materiallaw.energy(f,s)` with respect to C, multiplied by that ply's passive multiplier. Use the default constants and differentiate the entire energy, including the smooth tension factors. C is the full symmetric right Cauchy–Green tensor. The derivative uses the Frobenius pairing over all nine entries, so a perturbation of both xy and yx counts both entries. Differentiate before restricting to the isochoric path. The volumetric penalty has zero stress on this path.
* Add the output of `visco_green` at the common viscosity and the stress from `active_fiber` at the ply's active tension. The material object receives C and its instantaneous derivative from the supplied kinematics.
* The scalar active tension obeys the supplied `activestress_activation.tau_act` law with `alpha_min=-30`, `alpha_max=5` in inverse seconds, `sigma0` equal to contractility and the stated dt. Its dimensionless `act_curve` at physical time t is (1+tanh((u−0.160)/0.012))(1−tanh((u−0.484)/0.012))/4, where u is t in seconds minus that ply's shift converted to seconds. A positive shift delays both transitions. The prescribed curve extends to negative u. No pre-beat integration is implied.

## Scoring

Every coupon must meet all output, labeling and physical bounds above. In every transfer test, the absolute difference between every returned stress scalar and an independent constitutive evaluation **at the returned parameters** must be at most 0.000001 kPa. This is a numerical consistency check. It is separate from the error against the latent tissue.

Within a regime take the arithmetic mean of each error below over all coupons. For paired properties also weight both plies equally regardless of thickness. Pooled scores are arithmetic means of the 12 regime scores. Every pooled score and every individual regime score must be at or below its column limit. Compare unrounded values. Reward is 1.0 only if all requirements hold, otherwise 0.0.

| Error per coupon (estimate vs latent truth) | Pooled maximum | Each regime maximum |
|---|---:|---:|
|Mean absolute angle error, degrees|0.214|0.304|
|Mean absolute natural log of estimated / true passive multiplier|0.0149|0.02638|
|Mean absolute contractility error, kPa|0.9|1.133|
|Mean absolute shift error, ms|0.157|0.227|
|1000 times absolute viscosity error, Pa s|8.04|9.78|
|Transfer stress error, kPa|0.144|0.174|

Transfer stress error for each coupon is the square root of the arithmetic mean of squared differences between returned and latent clean transfer stresses across all three channels and all frames of the separate test. Take that root before averaging over coupons. No alignment, correction of offsets, removal of frames, ranking, rounding or clipping is applied by the verifier.
