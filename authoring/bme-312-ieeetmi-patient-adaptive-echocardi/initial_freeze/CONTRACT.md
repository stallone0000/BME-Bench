# Focused sector cine contract

## Geometry and timing

One case is one synthetic subject. All images have 96 rows and 96 columns. A row r is a depth sample at (r+0.5) × 150/96 mm. Column j is a steering angle of −45 + (j+0.5) × 90/96 degrees. Indices start at zero, rows increase away from the probe, columns increase toward the right of the sector. The sector does not wrap. Each pixel is a dimensionless compressed envelope in [0,1], with 0 representing −60 dB and 1 representing 0 dB. All losses use that normalized scale. There is no scan conversion, invalid wedge or hidden spatial crop.

A fully acquired calibration image at t=0 precedes 18 sparse frames, t=1 through 18. Frame centers are 25 ms apart. All lines in a batch are simultaneous for scoring. At 1540 m/s and 150 mm depth, 12 round trips occupy about 2.34 ms of the 2.4 ms cine allocation. No saving or borrowing pulses or receive slots. Calibration is outside both budgets.

## What the receiver measures

The target X is the full calibrated B-mode frame. Each ordered batch B has 12 distinct angles. Its **first four** entries H use the calibrated path, returning X exactly over all depths. Its remaining eight entries F use the fast path. Each transmit yields just one column through its assigned path. A zero or one can be a genuine reading on either path. Only H has guaranteed exact values.

The apical cardiac phantoms have a bright moving myocardial shell, dark cavity, neighboring chambers, leaflet echoes and spatially correlated log-envelope speckle. Calibration and cine share a grid and scale. Material texture persists under smooth two-coordinate deformation with bilinear resampling and edge replication. Local structures can change independently. Contraction speed, strain, rotation, probe drift, abrupt displacement, speckle decorrelation, fluctuations, moving acoustic shadow and global depth-dependent brightness changes vary. These effects belong in X, including real attenuation extending from an intermediate depth into the far field. There is no phase, landmark, regime label or future view.

Representative scales for the scored cines are a ventricular half-width around 13–17 columns, motion of several samples over the cine, probe steps around one sample, and correlated material speckle on the order of one depth sample and one to two columns. Intrinsic log-amplitude fluctuations are typically around 0.01–0.025 RMS. Sector-wide changes of a few hundredths can coexist with local distal attenuation around 0.1 or greater. These scales describe simulated variation, with no additional pass conditions.

The beamformed fast reading at (r,j) follows

    z = (r − 47.5)/47.5
    Y = clip(0.30 + a(t) (X − 0.30) + b(t,j) + z c(t,j) + A(t,r,j) + N(t,r,j), 0, 1)

The common display slope a lies in [0.65,1.35]. The log gain offset b and depth compensation c each have a common frame component (absolute values up to 0.13 and 0.10 respectively) plus independent zero-mean Gaussian line fluctuations (standard deviations up to 0.020 and 0.015). Common settings can jump together multiple times within a cine and drift between jumps. A is intermittent signed clutter or suppression, localized in depth, with peak magnitude up to 0.25 and typical width of several depth samples. Affected beams can cluster in moving angular bands. N is independent zero-mean Gaussian read noise with standard deviation up to 0.008. The receiver settings, affected locations and noise draws are hidden. Fast path effects are absent from X. No calibration pairs at matching coordinates are supplied during cine.

## Required modules and ordering

Only `perception.py` and `selection.py` are submission files. Preserve their class names and call signatures. Use NumPy arrays. The evaluator uses the supplied `agent.Scanner`, `buffer.py` and `entropy.py` unchanged. It creates fresh instances for each case. Internal state across steps of one case is allowed. Treat all arguments as read-only. No cross-case state, external data, accessing evaluator state, patching other modules or side channels. No standalone entry point is used.

* `Perception(calibration)` receives the full float64 image. `Selector(width, n_actions)` receives 96 and 12. The first batch is [4,12,20,28,36,44,52,60,68,76,84,92] in that order.
* Once frame t has been acquired, `Perception.posterior_sample(measurements, mask, previous, seed)` runs exactly once. The first two arguments have shape (96,96,3), float64 and bool respectively. Their last axis contains t−2, t−1, t in that order. Negative times are zero and unmeasured, calibration is fully measured. Missing values are zero. Only the mask determines availability. It includes both paths. Measurements are the actual receiver values, including fast readings in the two history slots. Before each call the scanner sets `self.reference_lines` on the Perception instance to a read-only length-four integer array containing the current H in order. `previous` is None at t=1, then the exact array returned on the preceding call.
* Return a finite float64 ndarray of shape (4,96,96,3) in [0,1]. The last axis has the same time alignment. For each particle, slots 0 and 1 must equal the last two previous slots exactly, or zero and calibration on the first call. Slot 2 is a hypothesis for the current frame. Every hypothesis must equal the calibrated samples on H exactly. On F it must estimate X and may differ from Y. Particle indices are persistent. The scanner uses the unweighted mean of the four current hypotheses and copies H only over that mean. This is the scored image. Committed outputs cannot be revised.
* Next, `Selector.sample(particles, entropy, current_lines, seed)` receives the four current hypotheses (4,96,96), a (96,96) pixel disagreement map computed by the supplied entropy module with scale 0.05, and the current length-12 integer index array. Use the current belief to plan the next acquisition. Return a one-dimensional integer array of 12 distinct column indices from 0 to 95. The order is preserved in the next callback. It assigns H and F for the next frame. Permutations within a path have no direct effect on scoring. Each sector column must be at most 7 index steps from a selected line, including at the ends. A repeated line from an earlier frame is legal. The final t=18 decision must be valid but is never acquired. No step can see any part of t+1 before committing all of its indices.
* Each case starts with base seed 0. Each step uses the three Python integers from NumPy SeedSequence(base seed).generate_state(3).tolist() for posterior sampling, selection and the next base seed respectively. If using randomness, seed it deterministically. Equal candidate actions can be resolved by any deterministic rule. Distances use the minimum absolute index difference, with tied distances counted once. Equal hypotheses are allowed. There is no target ordering of hypotheses. The same input prefix must yield identical hypotheses and actions, including across fresh instances after other cases.

## Scoring

All six losses are minimized. Let R denote the scanner image and E = R − X. Set E at calibration to zero. Use all t=1…18 except where specified. Each mean gives equal weight to each specified element across the evaluation group. Take each square root once after pooling.

1. **Image** is the square root of mean E² over all pixels.
2. **Fast recovery** is the square root of mean E² over all depths of F, including saturated and artifact-affected readings.
3. **Motion** is the square root of mean (E at t − E at t−1)² over all pixels, restarting at each calibration. No division by frame time.
4. **Reference regret** measures missed opportunities to capture moving interfaces on H. At t=2…18 let D be the centered angular difference (X[r,j+1] − X[r,j−1])/2, with X[r,1] − X[r,0] at j=0 and X[r,95] − X[r,94] at j=95. Let w[j] be the sum over depths of D² + 0.35 (X at t − X at t−1)². For a set S let U(S) be the sum of w over columns within 3 indices (inclusive) of any member, counting each column once. M is the maximum U over all sets of four distinct sector indices, ignoring other batch constraints. The loss is the square root of the mean over frames of max(0, 1 − U(H)/M), using zero for a frame with M=0.
5. **Refresh** uses t=3…18. For each column j take the minimum absolute distance in column indices to any line in the union of B at t, t−1 and t−2. Average the squared distances over columns and frames. Both paths count. There is no square root.
6. **Interval** scores nominal 80% uncertainty. For every pixel outside H, including F, L and U are the minimum and maximum current particle values. Average U − L + 10 max(0, L − X, X − U) over these pixels.

Use acquisitions actually made at t for all six losses. There are eight hidden regimes with ten independent cines each. All ceilings apply both to the pooled 80 cines and separately to every ten-cine regime as indicated. Compare unrounded float64 values inclusively. Additional interface-only runs can include constant, static, dark, saturated or abrupt-change inputs in [0,1], repetitions and shared prefixes. Every interface and physical constraint applies on every call. Any violation or exceeded ceiling gives reward 0.0. Passing all checks gives 1.0.

| Loss | Pooled ceiling | Ceiling in every regime |
|---|---:|---:|
| Image | 0.0284 | 0.0298 |
| Fast recovery | 0.0275 | 0.0293 |
| Motion | 0.0249 | 0.0258 |
| Reference regret | 0.1870 | 0.1950 |
| Refresh | 0.8900 | 0.9120 |
| Interval | 0.0950 | 0.1000 |

Use the installed Python 3 stack offline. Stay within two CPU cores and 3 GiB combined working memory. The full verification timeout is 600 seconds, including any interface checks and scoring. Runtime within that limit has no effect on quality scores. The supplied smoke check exercises the interface only.
