# Reconstruction contract

The instrument combines a twelve-channel voltage simulator with a moving ventricular surface. Recover the latent state of each beat in an independent study. Both instruments observe the same state, but only the voltage monitor sees contact distortion. The target is the clean state, including spatial variation, common timing, and true beat-to-beat changes. This is an engineering phantom with calibrated lead responses. The channels mimic lead territories and do not obey exact limb-lead identities.

## Submission boundary

* Implement `measure(trace, calibration)` in `acquisition.py`. Implement `Encoder.recover(self, location, uncertainty, study)` in `ecg_mesh_model.py`. Keep the original file through the line before `    def recover(` byte-identical, except trailing whitespace. Keep that method declaration at that indentation. Leave `phantom.py` byte-identical. You may add local Python helpers. Do not replace, patch or shadow the calibrated instrument.
* Each interface runs in its own persistent Python process with /workspace on the module path. The second stage receives only the two arrays and study metadata below. Return finite real floating NumPy arrays of exactly the specified shapes. Values travel as float64. Standard output is reserved for the harness. Work deterministically, offline, on CPU within 3 GiB total, two cores and 570 seconds for all studies including scoring. No persistent files, subprocesses, cross-study learning, interprocess communication outside this interface, or inspection of verifier files. There is no training split. Use `python3 smoke.py` for an interface check.
* B consecutive beats within a study are available together. Smoothing in either time direction is allowed. There is no time continuity between studies. Each graded study has B = 48. The smoke example has B = 2. Arrays use zero-based indices and all time intervals specified by sample lists include both listed endpoints.

## State and clock

Return `x` of shape (B,5,5) from recover. The second axis indexes, in order, depolarization shift, repolarization shift, log QRS gain, log T gain and contractile reserve. The last axis is the spatial coefficient index in `phantom.basis` order. These are dimensionless coefficients. `phantom.fields(x)` gives (B,12,5) physical values at the calibrated channel angles, accounting for the scales [4 samples, 10 samples, 0.18, 0.25, 1]. Positive shifts are later, logs are natural, and 0 log gain is unity. The reserve field acts on the surface directly.

Each spatial column is an independent zero-mean Gaussian process. Its five simultaneous coefficients have covariance `cov` (5,5). Given beat i, the next column has conditional mean `rho[i]` times that column and innovation covariance `(1-rho[i]**2)*cov`. Innovations are independent in time. Array `rho` (B-1,) includes the transitions with abrupt changes in rhythm. Beat zero has the marginal distribution.

## Voltage monitor

Input `trace` (B,12,600) in mV follows I, II, III, aVR, aVL, aVF, V1 through V6. Sample n is 2n ms from the nominal R trigger in a 1200 ms cycle. Each beat is an independently acquired window. QRS time is signed on [-300,299] samples around the trigger. The P component is fixed at 512 and the T centre is given by `tp` in samples. There is no realignment to the measured maximum. `calibration` is a dict of float64 arrays with `mv` (12,) positive channel factors in mV, and scalars `tp`, `sigma` (mV), `ar` (lag-one noise correlation). All scalars in the interfaces are zero-dimensional arrays. Fixed channel signs, templates, superposition and clock conventions are defined by `phantom.voltage`.

The following acquisition statistics apply independently to each beat and lead unless specified. Gaussian perturbations have zero mean unless stated. Standard deviations are given in the corresponding physical units.

* A contact fault perturbs **all four** electrical quantities before voltage synthesis. Conditional on a fault, the four additive perturbations are independent Gaussian with means [0, 0, -0.20, -0.20] and standard deviations [5, 10, 0.29, 0.32]. The fault probability is study-dependent, typically around one in five. No contact indicator is supplied.
* Additive baseline variation has independent Gaussian coefficients on 1, u, cos(πu), sin(πu), with standard deviations [0.13, 0.07, 0.055, 0.055] mV and u = 2n/599 - 1. Electronics noise is stationary Gaussian with covariance `sigma**2 * ar**abs(i-j)` within this window, without wraparound.
* Short contiguous intervals, potentially crossing index zero modulo 600, may have extra broadband noise or missing samples. Whole lead-beats and entire channels may be absent. Every missing voltage is NaN. No missingness is encoded as a numeric zero.

Return `(location, uncertainty)`, two (B,12,4) arrays representing the first four electrical quantities at the contacts and their strictly positive uncertainty scales, in the order and units above. These intermediate estimates are for your reconstruction stage, with no separate accuracy target. Choose finite placeholders and positive scales for unobserved entries.

## Mechanical monitor

The `study` dict contains the calibration entries, `rho`, `cov` and these arrays. All inputs are float64 except the two integer index arrays.

| Key | Shape | Meaning |
|---|---|---|
| radii | (3,) | x and y semiaxes and axial length in mm |
| vertex, frame | each (B,64) | observation indices |
| beam | (B,64,3) | unit direction in fixed Cartesian coordinates |
| tags | (B,64) | signed projected displacement in mm |
| noise, bias | scalar each | point and track standard deviations in mm |

The calibrated forward code is normative. `phantom.render(encoder, x, study)` returns clean voltage, lag, phase and coordinates. The timing encoder uses float32 on the unpadded 600-sample cycle with circular boundaries, lag in samples relative to II, positive for later channels. The reference is always the reconstructed clean II, even during outages. `phantom.tracks(x, phase, study)` gives the ideal measurements. They are dot products of the displacement from rest with the supplied beam. In each beat, entries 8k through 8k+7 form one track with a common Gaussian additive offset of standard deviation `bias`. Independent Gaussian point errors of standard deviation `noise` are added. A minority of points have an additional independent broad Gaussian tracking error of standard deviation 3.8 mm. No other motion or timing offsets apply.

Frame f is at 24f ms, f = 0 through 49. Frame 0 is rest, frame 50 wraps to frame 0 of the **same** beat. There is no interpolation. Coordinates are right-handed x,y,z in mm with the origin at the apical tip, positive z toward the base. Vertex 24i+j is ring i (0 through 7 from apex toward base), azimuth 2πj/24 measured from +x toward +y. Only azimuth wraps. Compare corresponding vertices directly without alignment, centering or scaling.

## Binary decision

The fixed instrument renders your returned coefficients and the latent clean coefficients separately. All 12 regimes must pass. Each contains four independent studies. For each error array below take the root mean square over all its entries **within each beat**, then the arithmetic mean over beats and studies within a regime. The pooled score is the unweighted arithmetic mean of the 12 regime scores. There is no trimming, percentile selection, best-match assignment or tie breaking. Both limits in every row are inclusive, evaluated without rounding.

| Error within one beat | Pooled limit | Each regime |
|---|---:|---:|
| Clean voltage difference over all channels and samples, mV | 0.0061 | 0.0078 |
| Delay difference for detail indices 0 and 1, ms | 0.405 | 0.511 |
| Delay difference for detail index 2, ms | 2.215 | 2.84 |
| Euclidean position error per frame and vertex, mm | 0.252 | 0.282 |
| Euclidean velocity vector error per frame and vertex, mm/s | 1.168 | 1.29 |
| Relative area error per frame and facet | 0.00938 | 0.01055 |

* Delay errors are twice the signed sample differences returned in the lag arrays. Exclude only channel II. Include every other channel whether recorded or missing.
* Velocity at f is (position at f+1 minus position at f) divided by 0.024 seconds. Use the cyclic endpoint above. The Euclidean errors are vector norms before RMS, with no division by three.
* For each vertex (i,j) with i < 7, form the ordered cross product C of the two edges from that vertex to (i,j+1 modulo 24) and (i+1,j). The error is (norm of predicted C minus norm of true C) divided by the norm of true C at frame zero, using that same facet.

Every beat must also satisfy all of these hard limits. Each coefficient has absolute value at most 6. Each vertex must stay within 24 mm of its frame-zero position and travel at most 3.5 mm between consecutive frames including wrap. Each predicted C must have strictly positive dot product with its own frame-zero C. The interface, pooled limits, regime limits and physical checks must all pass for reward 1.0. Any failure yields 0.0.
