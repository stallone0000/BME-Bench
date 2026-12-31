# Proportional finger interface

## Integration boundary

Run from /workspace with Python 3. Replace the code **below** the line
`# Extension point` in each of `recipes/features.py` and `outputs/filters.py`.
Keep the marker, the bytes above it and every other shipped Python file intact.
You may add local helper modules. Only these two extension points are called.
The other shipped Python sources and the protected prefixes are checked by digest.
Keep the existing imports and callbacks functional. No edits to the runner, runtime
patching, side channels, external data, network, file-based state, subprocesses,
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
in each stream. The output deadline and reference timestamp are both
36(t+1) ms. There is one live call and one immutable decision per tick.
The next tick is delivered only after that decision. No lag alignment or
retrospective corrections are performed.

Channel 16c+r is row r in column c. Rows 0 to 15 advance around the arm in
increasing channel order, origin at the seam. Column 0 is distal, column 1
proximal. Contact spacing is approximately 1–1.5 cm around and 2 cm along
the arm. Fixed preprocessing in pipeline.py includes continuous causal
line filtering (50 or 60 Hz, first sample steady-state initialization) and
spatial smoothing with circular row boundaries and zero exterior columns.
The last 360 processed samples, oldest first, include the current tick.
Unavailable history on the left is zero. Calibration history is discarded
before live signal processing.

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
activation envelope of its 72 samples. There is no unknown guide delay.

Calibration includes neutral, isolated ramps, positive holds at full and
partial flexion, and returns to neutral for all four digits. Live trials
include holds and overlapping movements of up to three digits. Both
streams start at rest. Each stream has 300–1000 ticks in evaluation.
The public smoke uses shorter, artificial inputs only for schema checks.

Signals are simulated interference EMG. Each wearer's muscle territories
overlap. Several spatially coherent contributions can have different
polarities, and their amplitudes scale with voluntary recruitment. Live
conditions can change during a movement. Expect fatigue, changes in
electrode gain, circumferential displacement up to two rows in either
direction, poor contact, line pickup, low-frequency motion transients,
background noise and involuntary activity. No fault flags are supplied.
The reference excludes involuntary activity. The same wearer retains the
same anatomical layout throughout calibration and live use.

## Actuation and rejection

At every live tick each drive must be in [0,1], the sum at most 2.6 and
each absolute change from the previous drive at most 0.20. The previous
drive before tick zero is the zero vector. Each inequality permits 1e-9
absolute overshoot. Invalid shapes, non-finite data, errors, a safety
violation or failure to complete give zero reward.

The fixed servo produces pose p at tick t by averaging drives u at ticks
t-k for k from 0 through min(2,t), weighted by exp(-k²/2) and normalized
by the sum of those weights. There is no initial zero in this average.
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
| Hold error | settled holds | 0.0665 | 0.0796 |
| Open and fine control | w = 1 at y = 0, w = 8 at 0 < y ≤ 0.25, otherwise w = 0 | 0.064 | 0.071 |
| Closing error | Δy > 1e-9 | 0.115 | 0.133 |
| Release error | Δy < -1e-9 | 0.091 | 0.104 |
| Hold motion | settled holds, z = Δp | 0.026 | 0.0299 |

Errors use normalized flexion units and motion uses normalized flexion
per tick. All maxima are inclusive, compared in float64 without rounding.
At least 11 of the 12 regime hold-motion scores must also be at most
0.02785. Count every regime separately, including equal scores.
A valid submission satisfying every maximum receives 1.0. Otherwise it
receives 0.0. No ranking, tie breaking or partial credit applies.
