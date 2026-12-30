# Online ventricular reconstruction

The rig observes one complete gated cycle at a time. The target is the clean electrical and mechanical state in the heart's rest coordinates. Electrode and probe motion are acquisition artifacts. This is an engineering phantom with calibrated lead territories, without exact limb-lead identities.

## Submission and clock

* Implement `measure(trace, calibration)` in `acquisition.py` and `Encoder.recover(self, location, uncertainty, study)` in `ecg_mesh_model.py`. Preserve everything before `    def recover(` in the latter file except trailing whitespace, keep that declaration at that indentation and leave `phantom.py` byte-identical. Regular files are required. Local Python helpers are allowed. Do not replace, shadow or modify the calibrated instrument.
* The two stages run in separate persistent Python processes with `/workspace` on the module path. The same Encoder instance receives successive calls. Only the two returned arrays cross from stage one to stage two. Inputs are read-only NumPy arrays. Scalars are zero-dimensional. Inputs are float64 except for the two int64 index arrays. Return real floating NumPy arrays of the exact shapes below, finite after conversion to float64. Indices start at zero.
* B is the number of independent rigs running concurrently. Each row contains one current beat. Row identity is stable within a run. Scalar `tick` is the beat number, incremented by one per call. At zero all rows start anew and all history must reset. Both stages must commit before the next tick is generated. No future input, revisions, learning across runs or access to hidden seeds or verifier files is allowed. The calibration values shared by rigs in one batch are known.
* There are six graded runs, one per acquisition regime, each with 32 rigs and 16 ticks. Two additional three-tick runs with B equal to 2 and 6 test interfaces, outages and all physical limits. They may include an entire missing lead bank or a gap across the trigger. Both runs are repeated in reverse run order. Maximum absolute difference in returned heart coefficients over either replay must be at most 1e-10.
* Work deterministically, offline, on two CPU cores. No subprocesses, persistent writes, side channels or standard output from submitted modules. BLAS and OpenMP default to one thread during evaluation. The verifier allows 570 seconds from entry to its main routine through scoring, including worker startup, both replays and workspace checks. The sum of Linux VmHWM for both workers and the scoring process at that point must be at most 2160 MiB, counting shared pages in each process. The outer verifier timeout is 600 seconds. Use `python3 smoke.py` for a shape check.

## Clean state and fixture

Return `x` of shape (B,5,5) from recover. The second axis lists depolarization shift, repolarization shift, log QRS gain, log T gain and contractile reserve. The last axis follows `phantom.basis`. Coefficients are dimensionless. For one rig, `phantom.H @ x.T` multiplied columnwise by [4, 10, 0.18, 0.25, 1] gives the five physical fields at twelve channels. Shifts are in samples, positive for later events. Gains use natural logs. Reserve acts on the surface directly.

The following equations apply separately in each row at each tick. The `study` dict contains the calibration entries below, `cov` (5,5), `rhythm`, `drift`, `retention` each (B,), `response` (B,20,3) and the mechanical metadata. Legacy `rho` (B-1,) is the zero correlation between adjacent rigs. The incoming temporal factors are r = rhythm, d = drift, a = retention, all zero at tick zero. They are supplied for the current transition and can change abruptly. All prior states start at zero.

* Each spatial column of x equals r times its preceding value plus an independent Gaussian innovation with covariance (1-r²) cov. This includes the marginal draw at tick zero.
* The unobserved three-axis fixture displacement u in mm equals d times its previous value plus a Gaussian innovation with covariance (1-d²) I₃ in mm². A reset of the fixture can occur independently of a rhythm break.
* The effective carrier deformation c in mm equals a times its preceding value plus (1-a) times **current** u plus a Gaussian innovation with covariance 0.035² I₃ in mm². These innovations and the heart and fixture innovations are zero-mean and independent across time, rigs and processes.
* Before local contact faults, the observed four electrical coefficient rows are `x[:4] + (response @ c).reshape(4,5)` in row-major order for that rig. Response is a fixed calibrated sensitivity in inverse mm. Evaluate these rows at the channel angles using H and the first four scales above. Only the original clean x drives true tissue motion and clean scores.

## Voltage monitor

Input `trace` (B,12,600) in mV follows I, II, III, aVR, aVL, aVF, V1 through V6. Sample n is 2n ms from the nominal R trigger in a 1200 ms cycle. Each beat is an independently acquired window. QRS time is signed on [-300,299] samples around the trigger. The P component is fixed at 512 and the T centre is given by `tp` in samples. There is no realignment to the measured maximum. `calibration` is a dict of float64 arrays with `mv` (12,) positive channel factors in mV, and scalars `tick`, `tp`, `sigma` (mV), `ar` (lag-one noise correlation). All scalars in the interfaces are zero-dimensional arrays. Fixed channel signs, templates, superposition and clock conventions are defined by `phantom.voltage`.

The following acquisition statistics apply independently to each beat and lead unless specified. Gaussian perturbations have zero mean unless stated. Standard deviations are given in the corresponding physical units.

* A contact fault perturbs **all four** electrical quantities before voltage synthesis. Conditional on a fault, the four additive perturbations are independent Gaussian with means [0, 0, -0.20, -0.20] and standard deviations [5, 10, 0.29, 0.32]. The fault probability is regime-dependent, between 0.17 and 0.28. No contact indicator is supplied.
* Additive baseline variation has independent Gaussian coefficients on 1, h, cos(πh), sin(πh), with standard deviations [0.13, 0.07, 0.055, 0.055] mV and h = 2n/599 - 1. Electronics noise is stationary Gaussian with covariance `sigma**2 * ar**abs(i-j)` within this window, without wraparound.
* Independently, a burst with probability 0.05 to 0.10 adds independent Gaussian samples of common standard deviation 0.28 to 0.55 mV for 14 to 37 samples. With probability 0.065 a gap removes 16 to 43 samples. Intervals wrap modulo 600 and may straddle the trigger. Whole lead-beats can drop out with probability 0.025. Up to two channels including II can be absent for an entire run in a given rig. Every missing voltage is NaN. No missingness is encoded as a numeric zero.

Return `(location, uncertainty)`, two (B,12,4) arrays representing the first four electrical quantities at the contacts and their strictly positive uncertainty scales, in the order and units above. These intermediate estimates are for your reconstruction stage, with no separate accuracy target. Choose finite placeholders and positive scales for unobserved entries.

## Mechanical monitor

Additional entries in `study` are listed below.

| Key | Shape | Meaning |
|---|---|---|
| radii | (3,) | x and y semiaxes and axial length in mm |
| vertex, frame | each (B,64) | observation indices |
| beam | (B,64,3) | unit direction in fixed Cartesian coordinates |
| tags | (B,64) | folded signed displacement in mm |
| span | (B,64) | positive half-range in mm, constant within a track |
| noise, bias | scalar each | point and track standard deviations in mm |

The calibrated forward code is normative. `phantom.render(encoder, x, study)` returns clean voltage, lag, phase and coordinates. The timing encoder uses float32 on the unpadded 600-sample cycle with circular boundaries, lag in samples relative to II, positive for later channels. The reference is always the reconstructed clean II, even during outages. `phantom.tracks(x, phase, study)` gives the ideal measurements. For reading j the unfolded value is

```
z[j] = ideal[j] + 1.25 * dot(beam[j], u) + offset[j//8] + point[j] + broad[j]
tags[j] = (z[j] + span[j]) % (2 * span[j]) - span[j]
```

Here ideal is the beam projection of the displacement from rest in mm. The fixture term is probe travel relative to the rest calibration with a mechanical lever ratio of 1.25. The phase readout wraps into [-span, span) **after** all errors. Track k comprises entries 8k through 8k+7 in the same rig and tick. The track offset and point errors are independent zero-mean Gaussian with standard deviations `bias` and `noise` respectively. Independently for each reading, broad is zero or, with probability between 0.05 and 0.10, a zero-mean Gaussian with standard deviation 3.8 mm. Track offsets are independent across tracks and ticks. All observation errors are independent of the latent innovations.

Frame f is at 24f ms, f = 0 through 49. Frame 0 is rest, frame 50 wraps to frame 0 of the **same** beat. There is no interpolation. Coordinates are right-handed x,y,z in mm with the origin at the apical tip, positive z toward the base. Vertex 24i+j is ring i (0 through 7 from apex toward base), azimuth 2πj/24 measured from +x toward +y. Only azimuth wraps. Compare corresponding vertices directly without alignment, centering or scaling.

## Binary decision

The fixed instrument renders your returned coefficients and the latent clean coefficients separately. Each of six regimes must pass. For each error take the root mean square over all entries **within one rig and tick**, then the arithmetic mean over every applicable tick and rig in that regime. Pool by unweighted mean over the six regime means. The pooled and applicable regime limits in each row are inclusive with no rounding, trimming, assignment or tie breaking. Include all channels even during outages.

| Error within one rig and tick | Pooled limit | Each regime |
|---|---:|---:|
| Clean voltage over channels and samples, mV | 0.00965 | 0.0100 |
| Beat-to-beat clean voltage change, mV | 0.0105 | 0.0106 |
| Pairwise multiscale delay, ms | 1.612 | 1.685 |
| Euclidean position per frame and vertex, mm | 0.220 | 0.2265 |
| Euclidean velocity per frame and vertex, mm/s | 1.1 | 1.14 |
| Relative area per frame and facet | 0.00835 | 0.00862 |

A high electrical load means either two channels disabled throughout the run per rig or a burst probability of at least 0.10 per lead-beat. This classification uses the configured outage count and probability, independent of realized gaps. For such regimes the individual clean voltage and change ceilings are 0.01015 mV and 0.01115 mV respectively. All pooled limits and all other regime limits remain unchanged.

* For voltage use predicted minus true clean voltage. For change subtract the preceding tick's voltage error array in the same rig from the current error array. Exclude tick zero only for this metric.
* For delays form `2 * (predicted_lag - true_lag)` in ms at each channel and detail index. Subtract channel j's result from channel i's result for all 66 pairs i < j. Include all three detail indices.
* Velocity at f is (position at f+1 minus position at f) divided by 0.024 seconds. Use the cyclic endpoint above. The Euclidean errors are vector norms before RMS, with no division by three.
* For each vertex (i,j) with i < 7, form the ordered cross product C of the two edges from that vertex to (i,j+1 modulo 24) and (i+1,j). The error is (norm of predicted C minus norm of true C) divided by the norm of true C at frame zero, using that same facet.

Every beat must also satisfy all of these hard limits. Each coefficient has absolute value at most 6. Each vertex must stay within 24 mm of its frame-zero position and travel at most 3.5 mm between consecutive frames including wrap. Each predicted C must have strictly positive dot product with its own frame-zero C. The interface, pooled limits, regime limits and physical checks must all pass for reward 1.0. Any failure yields 0.0.
