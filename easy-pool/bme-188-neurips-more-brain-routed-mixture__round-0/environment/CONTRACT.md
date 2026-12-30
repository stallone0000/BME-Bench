# Visual field recovery contract

## Entry point and ownership

Each subject is a new call to `brain_moe_encoder.instrument()(localizer, scan)` in a Python worker. All data arrive in memory. Implement only the bodies of these three methods. Their arguments after `self` and returns are as follows.

| File and method | Arguments | Return |
|---|---|---|
| brain_moe_encoder.py · BrainMoEMulti.calibrate | localizer | tuning W [V,2] |
| routers.py · ExpertRouter.subject_maps | scan, tuning | maps M [J,V,128] |
| brain_moe_encoder.py · BrainMoEMulti.recover | scan, maps | tuple of offsets O [R,B] and field X [N,128] |

Use plain native NumPy ndarrays, float64 except for int64 offsets. The model returns W, M, O, X and the frozen condition C in that order. Shapes are exact. Arrays use logical C order. Treat inputs as read-only. Calibration depends only on the localizer, maps only on tuning and the geometry. Use the computed maps in reconstruction. Each subject is independent. Retain no subject data between calls.

Imports inside method bodies and additional Python helper modules in `/workspace` are allowed. The verifier compares the syntax trees of the two modules above plus `base_encoders.py` and `prf.py` with the installed copies, excluding just those three method bodies. Leave all other code, class state and the evaluator intact. No monkey-patching, access to evaluation files, seed reconstruction, external data or network. No separate executable is invoked for your solution. CPU only, two cores, total working memory at most 3 GiB including the verifier. The whole verifier has 600 seconds. Use deterministic inference. The smoke fixture is shape-only, with smaller dimensions and arbitrary values. Its B is 1 and the fixture provides one choice for each tracker reading. Its method returns must have the specified shapes and finite values.

## Coordinates and subject model

A subject has one calibration run and R=3 test runs. The two dictionaries share the following subject data. Symbols in brackets give array extents. All indices start at zero, all real arrays are float64, integer arrays are int64 and masks are boolean.

* `xy[V,2]` gives the visual receptive-field centers in degrees relative to fixation, x rightward, y upward. `sigma[V]` is the isotropic standard deviation in degrees. V=384 voxels, ordered by acquisition slab. Each consecutive group of 24 belongs to one slab. `group[V]` identifies each voxel's vascular response class, independent of slab.
* `gaze[J,2]` gives candidate absolute fixation coordinates in the display frame, in degrees, J=25. A voxel center on the display is **xy plus gaze**. The display is an 8 by 8 sample grid with both axes running from −3.5 to +3.5 degrees inclusive at 1 degree intervals. Row zero has the smallest y. No wrapping, padding, pixel-area integration or interpolation of the grid applies.
* A field is a pair of signed, standardized visual contrast channels. Column `64*c + 8*row + col` gives the value for channel c. `cov[128,128]` is the population covariance of a single zero-mean Gaussian field. Different stimulus identities are independent. All presentations of an identity share exactly one field. No run-wise recentering or scaling is part of the target.
* Each voxel has two unknown signed sensitivities W in percentage points of BOLD signal change per unit contrast. They stay fixed across runs. Each true two-vector has magnitude between 0.6 and 1.4 and an unrestricted orientation. For a fixed gaze and voxel, the map row within channel c is an isotropic Gaussian sampled at the 64 grid points about the display center of that voxel. Its values are proportional to exp(−squared distance / (2 sigma²)), normalized over those 64 points to unit sum, then scaled by W[v,c]. This defines M for **every** gaze, including unused entries. `prf.create_prf_matrix` uses eccentricity in degrees and polar angle in degrees counterclockwise from positive x, with raw peak-one profiles.
* `noise[V]` gives marginal independent noise standard deviations and `modes[V,L]` gives scaled physiological spatial loadings, both in percentage points. `rho` is a scalar array giving the lag-one correlation per acquired volume, between 0 and 0.7.

`localizer['known'][72,128]` contains the localizer fields in identity order. These identities are disjoint from test identities. `scan['context'][4,N,2,32]` contains fixed independent latent probe queries, N=48. The four probe steps are in the order consumed by `condition`. They do not represent scanner time. The probe is a compact fixed measurement of sensitivity to decoded neural features. It uses synthetic shared weights and carries no stimulus labels.

## Acquisition

Each dictionary has a `runs` list. Within one run there are E events, E=72 in the localizer and E=N in each test run. T is the number of volumes in that run. The whole run is available offline, including all repetitions. Time index t denotes volume t at t seconds from run start. Event indices follow presentation time. Runs start independently with no signal carried over. There are no observations beyond their recorded boundaries.

| Run key | Meaning |
|---|---|
| `slot[E]` | Permutation giving the identity presented at each event |
| `epoch[E]` | Tracker epoch containing the event, B=2 contiguous epochs per scored run |
| `look[E]` | Tracker reading index within an epoch |
| `options[K,F]` | Absolute gaze index by candidate tracker origin and reading. K=F=5 |
| `h[G,T,E]` | Dimensionless response to each unit event, sampled at every volume for each vascular class, G=3 |
| `z[T,P]` | Measured temporal nuisance regressors including intercept, drift, respiration and motion, P=6 |
| `keep[T]` | True for observed volumes |
| `y[T,V]` | Measured signal in percentage points, with censored rows filled with zero |

Offsets give **row indices** in options. All localizer epochs and the first test run have origin row zero. The other test origins are unknown and may change at each epoch boundary. Event e in test run r uses gaze index `options[O[r,epoch[e]],look[e]]`. The origin at presentation applies to the entire response tail, even past a boundary. All offsets must match acquisition truth exactly. Candidate rows are distinct. The target is the actual discrete state, with no nearest-coordinate tolerance.

The clean evoked beta of a voxel for an event is the inner product of its map row at that gaze and the presented field. The clean BOLD signal at (t,v) is the sum over all events e of that beta times `h[group[v],t,e]`. The provided responses include onset fractions, hemodynamic delays, undershoot and end truncation. Use their given scale and alignment. No extra shift or temporal convolution is implicit.

Observed y is the clean signal plus three contributions.

1. The columns of z have unknown fixed coefficients per run and voxel.
2. Stationary zero-mean Gaussian noise has same-volume spatial covariance `diag(noise**2) + modes @ modes.T`. Cross-volume covariance is that matrix times rho to the absolute difference of original volume indices. A discarded volume still counts toward elapsed time.
3. Intermittent slice faults add independent zero-mean Gaussian readout errors across voxels in an affected slab at one volume. Occurrence is shared within that slab and unmarked even on retained volumes. Typical errors have standard deviation 1–2 percentage points. The fault rate is below 10% in expectation. No persistence of this additive component is assumed.

Only retained rows are observations. Censoring never removes events or changes h. All stochastic quantities are fixed before the call. This is a research phantom of stimulus-locked activation. It carries no clinical decision rule.

## Hard checks and scores

All outputs must be finite, with absolute W entries at most 2 and absolute field entries at most 8. Every map entry must agree with the definition for the submitted W within 1e-9 absolute error. C [4,N,32] must match the frozen `instrument().condition(X, scan['context'])` within 1e-8 absolute error per entry. That supplied computation is normative, in float64 and evaluation mode. Equal expert selection scores favor the lower input index. Each probe step uses its own query and the same field. The exact registration and numerical checks apply to every subject.

For each quantity A, error is the Euclidean norm of all entries of submitted A minus true A, divided by the Euclidean norm of all entries of true A. All denominators are positive. Use the following five quantities independently.

| Quantity | Pooled maximum | Maximum in any regime |
|---|---:|---:|
| W | 0.0265 | 0.0355 |
| X | 0.232 | 0.268 |
| Spatial differences of X | 0.369 | 0.441 |
| Clean test BOLD | 0.0653 | 0.0759 |
| C | 0.150 | 0.175 |

Spatial differences concatenate all horizontal right-minus-left and all vertical upper-minus-lower nearest-neighbor differences within each field channel, each edge once, with no boundary extension. Clean test BOLD concatenates all retained rows across test runs and all voxels, including damaged slabs, **before** nuisance and noise. The estimate uses submitted M, O and X. Truth uses the underlying sensitivities, gaze and fields. True C uses the same frozen probe and context on the true fields.

Each regime score is the arithmetic mean of the two subject errors for that regime. The pooled score is the unweighted arithmetic mean of all 12 regime scores. Both columns are inclusive limits on unrounded values. Reward is 1 only if all ten limits and every hard check pass, and 0 otherwise.
