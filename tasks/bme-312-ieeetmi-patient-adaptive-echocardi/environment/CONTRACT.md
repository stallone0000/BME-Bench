# Focused sector cine contract

## Geometry and timing

One case is one synthetic subject. All images have 96 rows and 96 columns. A row r is a depth sample at (r+0.5) × 150/96 mm. Column j is a steering angle of −45 + (j+0.5) × 90/96 degrees. Indices start at zero, rows increase away from the probe, columns increase toward the right of the sector. The sector does not wrap. Each pixel is a dimensionless compressed envelope in [0,1], with 0 representing −60 dB and 1 representing 0 dB. All losses use that normalized scale. There is no scan conversion, invalid wedge or hidden spatial crop.

A fully acquired calibration image at t=0 precedes 18 sparse frames, t=1 through 18. Frame centers are 25 ms apart. A transmit reveals the whole specified column of the target at that frame, including exact zeros. Simultaneity within a batch is assumed. No additional observation noise is applied after masking. At 1540 m/s and 150 mm depth, 12 pulses occupy about 2.34 ms of the 2.4 ms cine transmit allocation. No saving or borrowing pulses. Calibration is outside the allocation.

The hidden distribution consists of deforming apical cardiac phantoms with a bright myocardial shell, dark cavity, neighboring chambers, moving leaflets and spatially correlated log-envelope speckle. Tissue texture persists in material coordinates but can decorrelate. The calibration view and cine share a grid and scale. Continuous tissue displacements affect both coordinates, with smooth spatial variation except for local structure changes. Image resampling uses bilinear interpolation and edge replication. Regional deformation, probe motion, changes in attenuation and gain, additive fluctuations and variable contraction speed are unobserved. The scan contains no future calibration, phase label, landmark or regime ID. The inputs are already beamformed. Only the observed arrays and the stated geometry define the interface.

## Required modules and ordering

Only `perception.py` and `selection.py` are submission files. Preserve their class names and call signatures. Use NumPy arrays. The evaluator uses the supplied `agent.Scanner`, `buffer.py` and `entropy.py` unchanged. It creates fresh instances for each case. Internal state across steps of one case is allowed. Treat all arguments as read-only. No cross-case state, external data, accessing evaluator state, patching other modules or side channels. No standalone entry point is used.

* `Perception(calibration)` receives the full float64 image. `Selector(width, n_actions)` receives 96 and 12. The first acquired set is 4, 12, 20, …, 92.
* Once frame t has been acquired, `Perception.posterior_sample(measurements, mask, previous, seed)` runs exactly once. The first two arguments have shape (96,96,3), float64 and bool respectively. Their last axis contains t−2, t−1, t in that order. Negative times are zero and unmeasured, calibration is fully measured. Missing values are zero. Only the mask determines availability. `previous` is None at t=1, then the exact array returned on the preceding call.
* Return a finite float64 ndarray of shape (4,96,96,3) in [0,1]. The last axis has the same time alignment. For each particle, slots 0 and 1 must equal the last two previous slots exactly, or zero and calibration on the first call. Slot 2 is a hypothesis for the current frame. Every hypothesis must equal all observed values exactly. Particle indices are persistent. The scanner uses the unweighted mean of the four current hypotheses and copies measured pixels over that mean. This is the scored image. Committed outputs cannot be revised.
* Next, `Selector.sample(particles, entropy, current_lines, seed)` receives the four current hypotheses (4,96,96), a (96,96) pixel disagreement map computed by the supplied entropy module with scale 0.05, and the current length-12 integer index array. Use the current belief to plan the next acquisition. Return a one-dimensional integer array of 12 distinct column indices from 0 to 95. The returned order is preserved in the next callback and is immaterial to masking and scoring. Each sector column must be at most 7 index steps from a selected line, including at the ends. A repeated line from an earlier frame is legal. The final t=18 decision must be valid but is never acquired. No step can see any part of t+1 before committing all of its indices.
* Seeds are deterministic Python integers from the scanner, initialized at zero per case. If using randomness, seed it deterministically. Equal candidate actions can be resolved by any deterministic rule. Distances use the minimum absolute index difference, with tied distances counted once. Equal hypotheses are allowed. There is no target ordering of hypotheses or actions.

## Scoring

All six losses are minimized. Let X be the unmasked target, R the scanner image and E = R − X at the same t. Set E at t=0 to zero. For each evaluation group, use the following definitions.

1. **Image** is the square root of the mean of E² over all pixels and sparse frames.
2. **Detail** is the square root of the mean of (E[r,j+1] − E[r,j])² over all rows and j=0…94, all sparse frames. No division by angular pitch.
3. **Motion** is the square root of the mean of (E at t − E at t−1)² over all pixels at t=1…18 within each cine. No division by time.
4. **Local bias** is the square root of the mean squared value of the centered 5×5 arithmetic mean of E, using all pixels and sparse frames. Clamp each out-of-range row or column to the nearest valid index, with multiplicity. Divide each sum by 25.
5. **Missed detail** measures whether transmits reach the most structurally informative lines. For each t=2…18 compute D as the centered angular difference (X[r,j+1] − X[r,j−1])/2. At j=0 use X[r,1] − X[r,0], at j=95 use X[r,95] − X[r,94]. Define w[j] = sum over r of D[r,j]². Form the ratio of the sum of w for columns farther than 2 indices from every line actually acquired at t to the sum of all w. The frame loss is the square root of this ratio. A zero denominator gives zero. Average the frame losses. The prescribed t=1 batch is excluded only here.
6. **Interval** scores the nominal 80% uncertainty interval on unmeasured pixels only. Let L and U be the minimum and maximum of the four current particle values at a pixel. Average U − L + 10 max(0, L − X, X − U) over these pixels and t=1…18.

The suite has 12 hidden regimes with four independent cines each. For each loss use equal weighting of the specified elements across the group. For losses 1–4 take the square root once after pooling squares. The two groups of limits apply separately to all 48 cines together and to each four-cine regime. All comparisons are inclusive on unrounded float64 values. Every interface and physical constraint must hold on every call. Any violation or exceeded limit gives reward 0.0. Passing all checks gives 1.0.

| Loss | Pooled ceiling | Ceiling in every regime |
|---|---:|---:|
| Image | 0.0245 | 0.0292 |
| Detail | 0.0149 | 0.0180 |
| Motion | 0.0211 | 0.0250 |
| Local bias | 0.0142 | 0.0181 |
| Missed detail | 0.460 | 0.482 |
| Interval | 0.084 | 0.108 |

Use the installed Python 3 stack offline. Stay within two CPU cores and 3 GiB combined working memory. The full verification timeout is 600 seconds. Timing within this limit does not affect the losses. There is one small interface smoke check, with no quality feedback.
