# Proportional finger interface

## Integration boundary

Run from /workspace with Python 3. Replace the code **below** the line
`# Extension point` in each of `recipes/features.py` and `outputs/filters.py`.
Keep the marker, the bytes above it and every other shipped file intact.
You may add local helper modules. Only these two extension points are called.
The other shipped files and the protected prefixes are checked by digest.
Keep the existing imports and callbacks functional. No edits to the runner, runtime
patching, workspace writes during evaluation, side channels, external data, network, file-based state, subprocesses,
inspection of verifier internals or use of trial identity. Use deterministic CPU
computation and keep total working memory below 3 GiB. The complete evaluation,
including signal generation, has 600 seconds on two CPUs. No per-tick timing score.

Each independent wearer provides one calibration stream followed by one live
stream. The stream and actuator buffers start empty. A new Controller is built for
each wearer. A Python interpreter may be reused. State must be confined to that
instance and must not carry between wearers.

## Acquisition and timing

The fixed pipeline decodes 2,000 samples/s/channel, big-endian signed 16-bit,
38 simultaneous values in each sample. It uses channels 0 through 31 at
0.000286 mV/count and discards six auxiliary channels. Four consecutive
18-sample packets form one tick. There are no gaps. Local tick t starts at
sample 72t and ends after sample 72t+71, with t starting at zero separately
in each stream. Samples are contiguous in time with channel index varying
fastest. Conversion uses float32 before filtering in float64. The output deadline and reference timestamp are both
36(t+1) ms. There is one live call and one immutable decision per tick.
The next tick is delivered only after that decision. No lag alignment or
retrospective corrections are performed.

Channel 16c+r is row r in column c. Rows 0 to 15 advance around the arm in
increasing channel order, origin at the seam. Column 0 is distal, column 1
proximal. Contact spacing is approximately 1–1.5 cm around and 2 cm along
the arm. Fixed preprocessing in pipeline.py includes continuous causal
line filtering and spatial smoothing. The nominal fundamental (50 or 60 Hz)
is constant for a wearer. Five successive second-order notches at harmonics
1 through 5 each have 3 Hz bandwidth. Each starts in steady state for its
first input sample and carries state until that stream ends. At each sample
the spatial output is (0.5 times the central value plus the four orthogonal
neighbors) divided by 4. Rows wrap modulo 16 and exterior columns are zero.
The last 360 processed samples, oldest first, include the current tick.
Unavailable history on the left is zero. Calibration history is discarded
before live signal processing. In particular, the notch cascade is
initialized again on the first live sample. Packet boundaries introduce
no extra padding. The first four packets in each stream form tick zero.

## Required interfaces

* `recipes.features.describe(emg, envelope)` is a pure function used for
  every calibration and live tick. Inputs are NumPy arrays, a (32,360)
  float64 window in mV and a (32,) float32 vector of per-channel RMS over
  that entire window in mV. Return a finite real one-dimensional array-like
  of length D, 0 through 1100, constant for the session. The record is the
  32 envelope values followed by your D values, converted to float64.
* `outputs.filters.Controller(records, targets)` receives the complete
  (N,32+D) calibration records and the matching (N,4) normalized guide
  positions as float64 arrays in chronological order.
* `Controller.step(record)` receives one (32+D,) live float64 record
  and returns a finite real one-dimensional array-like of four drives u.
  Integer and floating numeric dtypes are accepted and converted to float64.
  Do not mutate input arrays. Live labels are unavailable.

The four coordinates, in order, are thumb flexion, index flexion, middle
flexion and ring flexion. Zero is fully open and one is full flexion.
All other hand coordinates are fixed at zero. The reference y is the
voluntary position for the current tick. It is synchronized with the
activation envelope of its 72 samples. Row t of targets labels calibration
record t. The first live decision uses only live tick zero and calibration. There is no unknown guide delay.

Calibration includes neutral, isolated ramps, positive holds at full and
partial flexion, and returns to neutral for all four digits. Live trials
include holds and overlapping movements of up to three digits. Both
streams start at rest. Each stream has 300–1000 ticks in evaluation.
The public smoke uses shorter, artificial inputs only for schema checks.
Interface probes can use shorter arrays and synthetic finite values,
including silent windows, arbitrary feature records and near-rail counts.
They require valid, deterministic outputs and input immutability. Accuracy
is scored only on complete wearer episodes. Independent runs sharing a
live prefix and calibration must agree on that prefix within 1e-9 per drive.
Feature calls with identical inputs must agree exactly.

## Physical operating range

The hidden data are simulated interference EMG. Each wearer retains the
same anatomy across streams. The guide gives the voluntary component only.
Its coordinates are in [0,1], with live sum at most 2.6. Live movements are
piecewise ramps and holds, with per-digit changes up to 0.11 per tick.
Sustained fine grips down to 0.10, rest, and overlapping starts and releases
all count. Recruitment follows the current tick's guide throughout its 72
samples, allowing a smooth transition from the preceding level over the
first 0–6 samples. Calibration includes at least 12 neutral ticks and
at least 12 isolated full-hold ticks per digit.

* Each digit recruits several independent, band-limited stochastic sources
  with overlapping, signed spatial fields. Expect two to four appreciable
  contributions per digit, with different polarities possible across rows
  and columns. The effective number of independent fields can be smaller.
  Voluntary source RMS scales approximately linearly with flexion. Fields
  add at the electrodes. Digit territories are distinct, with main centers
  typically separated by 2–4 rows and spatial widths of order 1–3 rows.
  Typical full-effort peak-channel RMS is 0.08–0.5 mV. Most carrier energy
  lies between 20 and 450 Hz. Calibration has intact contacts.
* Positive displacement moves a field toward larger row indices in both
  columns. Displacement relative to calibration lies in [-2,2] rows and
  can be fractional, static, or vary smoothly by up to 0.5 row per tick.
  The initial live placement may be anywhere in this range. The rate
  bound applies between consecutive live ticks, including rest.
  Electrode gains can drift individually within 0.55–1.55 times nominal,
  with array-wide geometric mean near unity. Fatigue can shift power toward
  lower frequencies and change recruitment amplitudes by about 25% or
  less. There is no prescribed time dependence or direction of change.
* Typical background is 0.005–0.020 mV RMS per electrode, with live
  increases up to threefold and possible common pickup. Up to three poor
  contacts may attenuate or lose signal, intermittently or persistently,
  and add broadband noise up to 0.35 mV RMS and hum up to 1.3 mV peak.
  Mains pickup can include harmonics, amplitude steps and frequency
  offsets up to 0.1 Hz at the fundamental. Motion artifacts can reach
  several mV, predominantly below 15 Hz.
* Involuntary activity includes brief focal twitches and spatially
  coherent bursts in other muscle territories, of comparable amplitude
  to voluntary contractions. These do not reproduce an entire calibrated
  digit pattern. Disturbances can coincide or change mid-grasp. No fault,
  placement, regime or trial-duration metadata are available.

## Actuation and rejection

At every live tick each drive must be in [0,1], the sum at most 2.6 and
each absolute change from the previous drive at most 0.20. The previous
drive before tick zero is the zero vector. Each inequality permits 1e-9
absolute overshoot. Invalid shapes, non-finite data, errors, a safety
violation or failure to complete give zero reward.

The fixed servo produces pose p at tick t by averaging drives u at ticks
t-k for k from 0 through min(2,t), weighted by exp(-k²/2) and normalized
by the sum of those weights. There is no initial zero in this average.
Thus p at tick zero equals the first live drive. Calibration commands
never enter the servo.
The verifier checks every pose component against this response to
absolute tolerance 1e-9. All performance measures use p.

## Scoring

Each observation is one live digit at one tick. Differences Δy and Δp
use the preceding tick of the same digit, with y and p at tick -1
defined as zero. A change is |Δy| > 1e-9. A settled hold requires y > 0
and no change at any of t-3 through t inclusive. Negative tick indices
count as unchanged. Masks may overlap. Write e = p - y.

Every score is sqrt(sum(w z²) / sum(w)) over the indicated observations.
Unless specified, w = 1 and z = e. Pool sums directly across wearers and
ticks before taking the square root. Each of 12 regimes contains four
independently calibrated wearers. Calculate the scores once over all 48
wearers and separately within each regime. All denominators are positive.

| Score | Observations | Pooled maximum | Each regime maximum |
|---|---|---:|---:|
| Hold error | settled holds | 0.0404 | 0.0612 |
| Open and fine control | w = 1 at y = 0, w = 8 at 0 < y ≤ 0.25, otherwise w = 0 | 0.0244 | 0.0302 |
| Closing error | Δy > 1e-9 | 0.0575 | 0.0695 |
| Release error | Δy < -1e-9 | 0.0675 | 0.079 |
| Hold motion | settled holds, z = Δp | 0.0172 | 0.0222 |

Errors use normalized flexion units and motion uses normalized flexion
per tick. All maxima are inclusive, compared in float64 without rounding.
At least 11 of the 12 regime hold-motion scores must also be at most
0.0205. Count every regime separately, including equal scores.
A valid submission satisfying every maximum receives 1.0. Otherwise it
receives 0.0. No ranking, tie breaking or partial credit applies.
