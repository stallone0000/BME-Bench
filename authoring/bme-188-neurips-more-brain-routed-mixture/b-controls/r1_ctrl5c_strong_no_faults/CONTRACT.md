# Visual field recovery contract

## Entry point and ownership

Each subject is a new call to `brain_moe_encoder.instrument()(localizer, scan)` in a Python worker. All data arrive in memory. Implement only the bodies of these three methods. Their arguments after `self` and returns are as follows.

| File and method | Arguments | Return |
|---|---|---|
| brain_moe_encoder.py · BrainMoEMulti.calibrate | localizer | tuning W [V,2] |
| routers.py · ExpertRouter.subject_maps | scan, tuning | maps M [J,V,128] |
| brain_moe_encoder.py · BrainMoEMulti.recover | scan, maps | tuple of offsets O [R,B] and field X [N,128] |

Use plain native NumPy ndarrays, float64 except for int64 offsets. The model returns W, M, O, X and the frozen condition C in that order. Shapes are exact. Arrays must be C-contiguous. Treat inputs as read-only. Calibration depends only on the localizer, maps only on tuning and the geometry. Use the computed maps in reconstruction. Each subject is independent. Retain no subject data between calls.

Imports inside method bodies and additional Python helper modules in `/workspace` are allowed. The verifier compares the syntax trees of the two modules above plus `base_encoders.py` and `prf.py` with the installed copies, excluding just those three method bodies. Leave all other code, class state and the evaluator intact. No monkey-patching, access to evaluation files, seed reconstruction, external data or network. No separate executable is invoked for your solution. CPU only, two cores, total working memory at most 3 GiB including the verifier. The peak memory charge is the sum of the verifier and worker peak resident sizes, at most 3072 MiB. The whole verifier has 600 seconds. Worker startup has 30 seconds, probe metadata 20, smoke 25, the component call below 60 and each full subject call 45. These limits include response transfer. Use deterministic inference. The smoke fixture is shape-only, with smaller dimensions and arbitrary values. Smoke dimensions are V=6, J=R=B=K=F=P=L=1, G=2, E=N=4 and T between 10 and 12. It has one segment, zero leakage and no slab faults. Its method returns must have the specified shapes and finite values.

## Coordinates and subject model

A subject has one calibration run and R=3 test runs. The two dictionaries share the following subject data. Symbols in brackets give array extents. All indices start at zero, all real arrays are float64, integer arrays are int64 and masks are boolean.

* `xy[V,2]` gives the visual receptive-field centers in degrees relative to fixation, x rightward, y upward. `sigma[V]` is the isotropic standard deviation in degrees. V=384 voxels, ordered by acquisition slab. Each consecutive group of 24 belongs to one slab. The first eight slabs pair in order with the last eight. `group[V]` identifies each voxel's vascular response class, independent of slab.
* `gaze[J,2]` gives candidate absolute fixation coordinates in the display frame, in degrees, J=25. A voxel center on the display is **xy plus gaze**. The display is an 8 by 8 sample grid with both axes running from −3.5 to +3.5 degrees inclusive at 1 degree intervals. Row zero has the smallest y. No wrapping, padding, pixel-area integration or interpolation of the grid applies.
* A field is a pair of signed, standardized visual contrast channels. Column `64*c + 8*row + col` gives the value for channel c. `cov[128,128]` is the population covariance of a single zero-mean Gaussian field. Test fields are drawn independently with this covariance, redrawing a batch if any absolute value reaches 7. All presentations of an identity share exactly one field. No run-wise recentering or scaling is part of the target.
* Each voxel has two unknown signed sensitivities W in percentage points of BOLD signal change per unit contrast. They stay fixed across runs. Each true two-vector has magnitude between 0.6 and 1.4 and an unrestricted orientation. For a fixed gaze and voxel, the map row within channel c is an isotropic Gaussian sampled at the 64 grid points about the display center of that voxel. Its values are proportional to exp(−squared distance / (2 sigma²)), normalized over those 64 points to unit sum, then scaled by W[v,c]. This defines M for **every** gaze, including unused entries. `prf.create_prf_matrix` uses eccentricity in degrees and polar angle in degrees counterclockwise from positive x, with raw peak-one profiles.
* `noise[V]` gives marginal independent noise standard deviations and `modes[V,L]` gives scaled physiological spatial loadings, both in percentage points. `rho` is a scalar array giving the lag-one correlation per acquired volume, between 0 and 0.7.

`localizer['known'][72,128]` contains the localizer fields in identity order, drawn from the same Gaussian. These identities are disjoint from test identities. `scan['context'][4,N,2,32]` contains fixed independent latent probe queries, N=48. The four probe steps are in the order consumed by `condition`. They do not represent scanner time. The probe is a compact fixed measurement of sensitivity to decoded neural features. It uses synthetic shared weights and carries no stimulus labels.

## Acquisition

Each dictionary has a `runs` list. Within one run there are E events, E=72 in the localizer and E=N in each test run. T is the number of volumes in that run. The whole run is available offline, including all repetitions. Time index t denotes volume t at t seconds from run start. Event indices follow presentation time. Runs start independently with no signal carried over. There are no observations beyond their recorded boundaries.

| Run key | Meaning |
|---|---|
| `slot[E]` | Permutation giving the identity presented at each event |
| `epoch[E]` | Tracker epoch containing the event, B=2 contiguous epochs per scored run |
| `look[E]` | Tracker reading index within an epoch |
| `options[K,F]` | Absolute gaze index by candidate tracker origin and reading. K=F=5 |
| `h[G,T,E]` | Dimensionless response to each unit event, sampled at every volume for each vascular class, G=3 |
| `retain[E-1]` | Fraction of adaptation retained across each consecutive event gap, strictly between zero and one |
| `strength[V]` | Dimensionless feedback coefficients, positive |
| `segment[T]` | Zero-based contiguous navigator interval labels, in time order |
| `leak[T,2]` | Two possible fractions of paired-plane signal in each voxel, in [0,0.5) |
| `z[T,P]` | Measured temporal nuisance regressors including intercept, drift, respiration and motion, P=6 |
| `keep[T]` | True for observed volumes |
| `y[T,V]` | Measured signal in percentage points, with censored rows filled with zero |

Offsets give **row indices** in options. All localizer epochs and the first test run have origin row zero. The other test origins are unknown and may change at each epoch boundary. Event e in test run r uses gaze index `options[O[r,epoch[e]],look[e]]`. The origin at presentation applies to the entire response tail, even past a boundary. All offsets must match acquisition truth exactly. Candidate rows are distinct. The target is the actual discrete state, with no nearest-coordinate tolerance.

### Contrast adaptation

The following equations apply in the localizer and all test runs. Write U for the identity-ordered fields in this run and j[e] for the event's absolute gaze index. For voxel v, d is the unadapted drive in percentage points, S is a dimensionless adaptation state and b is the adapted event amplitude. Each run starts with S[0,v] = 0.

```
d[e,v] = sum_k M[j[e],v,k] * U[slot[e],k]
b[e,v] = d[e,v] / (1 + strength[v] * S[e,v])
S[e+1,v] = retain[e] * S[e,v]
         + (1 - retain[e]) * d[e,v]^2 / (0.64 + d[e,v]^2)     for e < E-1
D[t,v] = sum_e h[group[v],t,e] * b[e,v]
```

Here 0.64 has units of squared percentage points. S uses all preceding events in presentation order. It persists across gaze changes and navigator boundaries, including events whose response peaks are censored. D is the clean tissue BOLD signal. The provided h includes fractional onsets, hemodynamic delays, undershoot and end truncation at its given scale. There is no further temporal shift.

### Paired-plane readout

A navigator reports two possible leakage fractions. One unknown binary label u per segment selects a column for every volume and pair in that segment. The label may repeat or change across boundaries. Navigator segments are independent of tracker epochs. The paired voxel is p(v) = (v + V/2) modulo V.

```
f[t] = leak[t, u[segment[t]]]
A[t,v] = (1 - f[t]) * D[t,v] + f[t] * D[t,p(v)]
```

This mixing conserves the signed sum of D within each pair at every volume. It applies to the complete evoked response at readout time, including earlier tails. The labels are latent and have no separate return value or accuracy check.

Observed y is A plus three contributions in scanner coordinates, added after mixing.

1. The columns of z have unknown fixed coefficients per run and voxel.
2. Stationary zero-mean Gaussian noise has same-volume spatial covariance `diag(noise**2) + modes @ modes.T`. Cross-volume covariance is that matrix times rho to the absolute difference of original volume indices. A discarded volume still counts toward elapsed time.
3. Intermittent slice faults add independent zero-mean Gaussian readout errors across voxels in an affected slab at one volume. Occurrence is shared within that slab and unmarked even on retained volumes. Typical errors have standard deviation 1–2 percentage points. The fault rate is below 10% in expectation. No persistence of this additive component is assumed.

Only retained rows are observations. Censoring never removes events or changes h. All stochastic quantities are fixed before the call. This is a research phantom of stimulus-locked activation. It carries no clinical decision rule.

## Hard checks and scores

All outputs must be finite, with absolute W entries at most 2 and absolute field entries at most 8. Every map entry must agree with the definition for the submitted W within 1e-9 absolute error. C [4,N,32] must match the frozen `instrument().condition(X, scan['context'])` within 1e-8 absolute error per entry. That supplied computation is normative, in float64 and evaluation mode. Equal expert selection scores favor the lower input index. Each probe step uses its own query and the same field. The exact registration and numerical checks apply to every subject.

The verifier also checks the following conditions.

* The frozen probe must remain in evaluation mode with its original parameter and buffer values. The starter syntax outside the three bodies must be unchanged. Repeating a subject in the same worker after other subjects must reproduce every output with maximum absolute difference at most 1e-12.
* A separate component call supplies a fresh subject and an arbitrary tuning array with entries in [−1.2,1.2]. Calibration and map construction must have their normal output types and shapes. The same map tolerance applies to this tuning. For recovery with this map and its negative, let X+ and X− denote the returned fields. Both calls must return finite arrays of the prescribed shapes and types. Offsets must agree, ||X+|| must exceed 1e−3, ||X− + X+|| / ||X+|| must be at most 0.05 and ||X− − X+|| / ||X+|| at least 1.5. All norms are Euclidean over all entries. Only the 36 scored subjects are compared with acquisition truth.

For each quantity A, error is the Euclidean norm of all entries of submitted A minus true A, divided by the Euclidean norm of all entries of true A. All denominators are positive. Use the following six quantities independently.

| Quantity | Pooled maximum | Maximum in any regime |
|---|---:|---:|
| W | 0.039 | 0.0467 |
| X | 0.224 | 0.259 |
| Spatial differences of X | 0.39 | 0.435 |
| Adaptation S | 0.077 | 0.087 |
| Clean test BOLD | 0.0745 | 0.0915 |
| C | 0.159 | 0.185 |

Spatial differences concatenate all horizontal right-minus-left and all vertical upper-minus-lower nearest-neighbor differences within each field channel, each edge once, with no boundary extension. Clean test BOLD concatenates all retained rows across test runs and all voxels, including damaged slabs, **before** mixing, nuisance and noise. Adaptation S concatenates all E pre-event states across test runs and voxels, including the initial zeros. Both derived estimates use submitted M, O and X in the equations above. Truth uses the underlying sensitivities, gaze and fields. True C uses the same frozen probe and context on the true fields.

Each regime score is the arithmetic mean of the three subject errors for that regime. The pooled score is the unweighted arithmetic mean of all 12 regime scores. Both columns are inclusive limits on unrounded values. Reward is 1 only if all twelve limits and every hard check pass, and 0 otherwise.
