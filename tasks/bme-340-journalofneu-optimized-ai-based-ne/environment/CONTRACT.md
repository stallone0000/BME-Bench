# Visual event recovery contract

## Deliverable

Work under `/workspace` in Python 3. Implement both functions below the existing
`# Estimation extension` lines in the indicated files. Keep each marker and every byte
above it intact. The grader verifies those prefixes and the complete files
`pipeline.py` and `readout.py` by hash. Additional helper modules may live in
the workspace. No separate executable or output files are read.

* `prepare_nsddata.estimate(data, train_betas)` returns `(response, state)`.
  Estimate a response for every run and parcel. State is any in-memory object
  needed for recovery within this subject.
* `regression_nn.recover(data, train_betas, response, state)` returns `beta`.
  Joint refinement is allowed. Changes to the response in place are included in
  the score. The two final arrays returned by `pipeline.solve(data)` must be
  finite floating NumPy arrays of the specified shapes.

Treat all input arrays as read-only. Each call is an independent offline subject.
All frames in that call may be used, including later frames and runs. No
information may carry over between subjects except fixed input-independent
constants. Use deterministic computation. Do not inspect the grader or other
processes, access hidden data, or depend on case order, seeds or identifiers.
Only the supplied observations are available for inference. No network or GPU.
The entire verification including readouts must complete in 600 seconds on
two CPUs. Keep total use below 3 GiB. The worker uses single-threaded BLAS for
loaded NumPy and SciPy libraries. Use `python3 smoke.py` for a small shape-only
check. Its random arrays are not a physical example.

## Coordinates and observations

A dictionary contains NumPy float64 arrays and zero-based integer index arrays.
The evaluated acquisition has R=3 runs, P=4 parcels, V=96 voxels, S=40 unknown
stimuli, A=16 anchors and L=320 independent localizer stimuli. Each parcel
contains 24 voxels. The smoke test uses smaller dimensions, so derive sizes
from the arrays. Voxels are already masked and coregistered. Column order is
shared within one subject and carries no neighborhood information.

| Key | Shape | Meaning |
|---|---|---|
| bold | R,T,V | Measured BOLD change in percentage points relative to baseline, including nuisance offsets. All T frames are real observations. |
| parcel | V | Integer parcel of each voxel. Lower half of parcel IDs are early visual, upper half higher visual. |
| onset | R,S+A | Increasing frame indices within each run. |
| event | R,S+A | Stimulus IDs aligned elementwise to onset. Each run is a permutation of the same ID set. |
| anchor | A,V | Known stimulus betas. Event ID −1 means row 0, −2 row 1, down to −A. |
| local | N,V | Noisy, individually calibrated localizer beta measurements in the same units as anchor. |
| label | N | Localizer stimulus ID from 0 through L−1. All occur, with three observations each in scored data. These IDs are independent of event IDs. |
| structure | L,16 | Unitless localizer structural descriptors in localizer ID order. |
| tokens | L,2,16 | Unitless contextual descriptors in the same order. Token 0 represents visual context and token 1 semantic context. |

The supplied preparation code computes `train_betas` of shape L,V as the
arithmetic mean over repeats in ascending localizer ID order. Localizer,
anchor and unknown stimuli are distinct samples from the same subject's visual
response distribution. Responses have correlated patterns across parcels,
with a small number of shared stimulus dimensions, different early and higher
visual preferences and additional voxel-specific variation. The localizer
has small independent measurement errors. It does not share scanner nuisance
traces with the runs.

## Physical target

One frame is one second, with frame zero at the start of each run.
The schedule uses brief impulse events on this grid, separated by 2 to 5
frames. T is common within a call, at most 320. Every event has its entire
response window inside the run. Include the baseline and trailing frames.
Runs start independently at rest.

* `response[r,p,l]` has shape R,P,30. It is the dimensionless **effective**
  vascular impulse response, including run and parcel gain, for lag l seconds
  from 0 through 29 inclusive. It is shared by every voxel in that parcel for
  the full run. The response is exactly zero outside this interval. Do not
  wrap, reflect, shift to the peak, or renormalize away gain.
* `beta[i,v]` has shape S,V. Row i corresponds to nonnegative event ID i.
  This is the signed activation in percentage points for unit peak gain,
  constant across runs. Return physical units before decoder standardization.
  Do not include anchors or observations from the localizer.

At frame t, each event contributes its voxel beta multiplied by the corresponding
response sample at lag t minus onset. Contributions add without saturation.
The vascular waveform starts at zero, has a smooth positive lobe peaking
several seconds later and a smaller, broader delayed undershoot. Peak delay,
dispersion, gain and undershoot vary. The scale is identifiable from the
anchors. Nuisance is additive. Expect baseline drift up to quadratic in run
time, temporally correlated voxel noise, a few shared physiological time
courses per parcel with heterogeneous voxel loadings, and occasional high
amplitude motion affecting a parcel. Interference can overlap stimulus
frequencies and spatial preferences. There are no censor flags, gaps, or
cross-run continuations.

Every subject must satisfy these hard bounds, inclusive. All absolute beta
values must be at most 8. Every response sample must lie in [−0.85,1.65],
with absolute lag-zero value at most 0.000001. Each waveform must have maximum
at least 0.45 with earliest maximizing lag in [2,10]. No clipping or realignment
is performed by the grader.

## Scoring

The fixed decoder in `pipeline.decode` receives the same localizer and
concatenated estimated and true betas, estimates first. It uses localizer-only
column statistics and deterministic calibrated readouts. No truth is passed
to the solver. The reference for feature fidelity is the **clean beta readout**
for the same subject. This measures damage introduced by acquisition and
recovery, independent of the readout's own feature prediction error.

For one subject let H and B be true response and beta arrays, and V and C
be the clean structural and contextual outputs. Hats indicate estimates.
Use the Euclidean norm over all entries, including every lag for H.
Each error is smaller when better.

| Error | Definition | Pooled maximum | Maximum in each regime |
|---|---|---:|---:|
| Response | ‖Ĥ−H‖ / ‖H‖ | 0.034 | 0.0415 |
| Activation | ‖B̂−B‖ / ‖B‖ | 0.126 | 0.141 |
| Structure | ‖V̂−V‖ / ‖V‖ | 0.180 | 0.201 |
| Context | sqrt(max(0, 2−2 mean(c))) | 0.097 | 0.114 |
| Tail activation | mean of the largest four stimulus errors e | 0.146 | 0.167 |

For each stimulus and token separately, subtract the mean of its 16 components
from each of the two context vectors. For resulting vectors x and y, c is
their dot product divided by max(1e−12, ‖x‖ ‖y‖). Average c equally across
all S times two pairs before taking the square root. For stimulus i, e is
the square root of the mean squared beta error over all voxels in row i,
in percentage points. Sort e descending, resolving ties by lower ID first.
Metrics use float64 after the fixed readouts, without rounding.

There are 12 hidden acquisition regimes. Eleven contain 20 independent subjects each and one contains 40, for 260 subjects in all.
For each column of errors, compute the arithmetic mean over subjects within
each regime, then the arithmetic mean over those 12 means for the pool.
All five pooled limits and all five limits in every regime must hold with
inclusive comparisons. Reward is 1 only if the entire run also satisfies the
interface and physical requirements. Otherwise reward is 0.
