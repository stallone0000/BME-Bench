from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s.replace('The submission process has 480 seconds\nfor the suite including imports.', '''The worker peak resident set must be at most 3 GiB. The
480 second wall budget runs from worker startup through the final reply,
including import, test generation, transfers and reference scoring.''').replace('CPU threads and 3 GiB total memory.', 'CPU threads.')
s=s.replace('The stereo\npair is simultaneous with global shutter.', '''This is the replay clock.
Both cameras use a global shutter. The delivered pair can be asynchronous.''')
i=s.index('## Observations')
j=s.index('## Measurement')
s=s[:i]+'''## Observations

All clocks below count frames at 30 Hz. Calibration, timing errors, outages,
motion, and associations can change between clips. No regime index is given.

* `pixels` is float64 (T,2,9,2), indexed by replay time, camera (left
  then right), marker, and (u,v). Missing detections are (NaN,NaN).
  Coordinates may fall outside the sensor. The three Python floats f,
  baseline and sigma are calibrated per clip. In the scored suite they
  lie in [530,625] px, [5.4,7] mm and [0.65,0.95] px respectively.
* At delivery t the inlier centre in camera c is the corresponding
  `stereo` projection of the true pose at t−d(t,c). Normally d is zero.
  Unmarked queue bursts delay **all** landmarks in one view by a common
  integer 1–3 frames for 6–12 deliveries. At most one head is late at
  any t. Captures can thus be skipped or repeated, including captures
  before t=0. Each delivered inlier has independent zero-mean Gaussian
  localization noise of standard deviation sigma per coordinate.
* Each camera can independently exchange labels 3 and 4 in sustained
  intervals, including their visibility. Other labels are fixed. Gross
  errors include isolated false detections and sustained displacement
  of a single track in one camera, typically several to tens of pixels.
  There are scattered losses, complete outages of 6–10 frames, extended
  jaw occlusion and possible monocular windows. Defects can overlap.
* `enc` is finite float64 (T+6,9) in the output units, axes and order.
  The wrist bus (first six columns) and distal bus (last three) have
  **separate**, unknown integer lags Lw and Ld in [−3,3], constant per
  clip. At row j the ideal wrist reads the wrist at j−3−Lw. Let u(j) be
  the column vector (a,l,r) at j−3−Ld. Before additive errors the distal
  bus reads u(j) + M (u(j) − u(0)). M is an unknown constant 3 by 3
  matrix of gain errors and cross-coupling, with signed entries of order
  0.06–0.10, bounded in magnitude by 0.21. The two lags may coincide.
  Extra samples follow the underlying motion outside the scoring window.
  Return only indices 0 through T−1. No verifier resampling applies.
* Both buses have additive offsets (order 1 mm or 0.03 rad), cumulative
  random drift (order 0.02 mm or 0.001 rad per step), smaller independent
  read noise and persistent jumps at shared **row** boundaries. A jump
  can affect multiple channels on both buses at once, with either sign,
  typically 0.4–1.7 mm or 0.02–0.09 rad. Measured values can exceed the
  physical output bounds.
* Motion includes smooth nonstationary translations, reorientation,
  independent articulation, rapid corrections and correlated closure.
  There is no promised trajectory basis, resting period or calibration
  segment. Six operating regimes emphasize rapid transport, fine closure,
  view delays, transmission coupling, partial visibility and combined
  disturbances respectively. All include multiple simultaneous defects.

## Interface and sensor checks

The same validity requirements apply to three unscored boundary clips
(T=10,26,26), including short motion, an out-of-range encoder and missing
optics at both ends with out-of-image detections. Checks outside the
scored suite can use simpler measurements, including zero lag, no
cross-coupling, clean or padded telemetry, f=550–560, baseline=6 and
sigma=0.5–0.8. The stationary smoke fixture checks the interface only.

Two paired checks (T=40) require genuine sensor response. Each pair uses
the same noise realization and zero lag. With unchanged encoder, displacing
the whole true optical trajectory by +3.5 mm in X must increase mean
returned X by at least 1.5 mm over the clip. With identical optics missing
at t=12 through 27 inclusive, compare encoder X perturbations
±4.5 exp(−0.5 ((j−3−20)/3)²) mm at row j. Mean returned X for the positive
case minus the negative case over t=16 through 23 inclusive must be at
least 2 mm. All probe outputs must obey the same physical limits.
One scored clip per regime is also repeated in reverse regime order after
the suite. Maximum absolute change across any returned entry must be
at most 1e−12. These checks are mandatory and contribute no score averages.

'''+s[j:]
s=s.replace('12 regimes of 48','6 regimes of 72')
p.write_text(s)
