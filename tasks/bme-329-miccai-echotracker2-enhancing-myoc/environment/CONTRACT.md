# Single-cycle wall tracking

## Acquisition and task

The input to the fixed engine is a grayscale 8-bit B-mode cine `video[t,y,x]`, an ordered float64 array of material points `query[n,xy]` on one ventricular wall and a single integer query frame `q_frame`. Follow that same tissue from base through apex to the other base. The polyline is open. Never sort, resample or close it in the returned paths. The two endpoints are separate material points.

Evaluation uses 128 × 128 images with square pixels, 24–28 frames (T) and 31 points (N). Pixel centres have integer coordinates from (0,0) at the upper left to (127,127) at the lower right. The coordinate axis is always (x right, y down). Time runs from index 0 at end diastole through T−1 at the next end diastole with uniform spacing of one frame. Both endpoints are observed. Probe motion can move the anatomy between them. The query can be anywhere in this interval. All frames may be used together. No temporal wrap, future-beat samples or missing labels are implied.

The phantoms model a curved muscular wall with spatially varying shortening, lateral motion and changes in local thickness. Anatomy, timing and probe pose vary. Material speckle, image contrast and echoes unrelated to the moving tissue can change during the beat. Short interruptions of the acoustic signal can affect an entire frame. No visibility mask or motion parameters are supplied. Every point counts even during signal loss. Strain here measures projected length changes and has no diagnostic interpretation.

## Submission interface

Work inside `/workspace`. Only `encoder.py`, `tracker.py` and any local Python helpers you add are submission code. The verifier calls the existing `operators.estimate_trajectories(video, query, q_frame, Tracker(), encode)`. The engine is checked byte for byte. A separate predictor or precomputed output is never called. Use only the arguments supplied to your modules. Do not inspect caller state, modify input arrays or engine functions, read test resources, communicate between clips or persist data. Use deterministic CPU computation with the installed libraries and two threads. A fresh Tracker is constructed per clip, in one Python process for the suite. Its state may persist across rounds of that clip.

The initial position array repeats the annotation at all times. Each of four rounds (iteration 0 through 3) computes all correspondences from the positions at the start of the round. No position changes between calls within that round. The following two interfaces are required.

### encoder.encode(iteration, level, link, patches_input)

This function is called in increasing level order (0,1), then increasing link order (0,1,2) within each level. The only image observations available to submission code are the local correlation arrays. The input is a possibly noncontiguous NumPy float32 array of shape (T,N,9,9,9,9). An entry at `[t,n,a,b,c,d]` is the inner product of two normalized feature vectors.

* The first is at target frame t, point n's current position plus offset (b−4,a−4) in feature pixels.
* The other is at source frame s, the same point's current position there plus offset (d−4,c−4) in feature pixels.
* Link 0 uses s = q_frame. Link 1 uses s = max(0,t−1). Link 2 uses s = max(0,t−h), with h equal to 3,5,3,6 in successive rounds. Coincident frames and duplicate links are retained.

Level 0 uses native pixels. Level 1 uses nonoverlapping 2 × 2 means starting at the top left. A native coordinate p maps to (p+0.5)/2^level − 0.5 on either feature axis before adding offsets. Each feature image uses a centred 9 × 9 local mean and population variance over in-bounds samples. The contrast value is z = (intensity − mean) / sqrt(variance + 36). The descriptor consists of (z,1) at the current time and the same pairs at the previous and next times scaled by 0.24. Time indices clamp to the nearest endpoint. Each vector is normalized to unit Euclidean length before bilinear sampling with zero extension and normalized again after sampling. A zero vector stays zero. The fixed float32 implementation in `operators.py` defines roundoff.

Return a finite NumPy array of float32 or float64 with shape (T,N,D), where 1 ≤ D ≤ 96. Its channel meanings and D are yours to define for each call. Only the returned tokens should carry information from the encoder to the tracker.

### tracker.Tracker().joint_refine(iteration, pos_guess, q_frame, sources, corrs_pyr)

The engine calls this method once per round. `pos_guess` is the current float64 (T,N,2) position array in native coordinates. `sources[link,t]` is the integer source index defined above, shape (3,T). `corrs_pyr[level][link]` holds a copy of the corresponding tokens. The outer container is a list and each level is a tuple.

Return a finite NumPy float32 or float64 array of shape (T,N,2) giving additive changes in native pixels. The engine adds these simultaneously in float64. After **every round**, all positions must remain in the closed image bounds and each query coordinate must differ from its annotation by at most 0.00001 native pixels. There is no implicit clipping or query reset. Only the final positions are scored for accuracy and the following physical limits.

## Physical checks

Write P for the final prediction, Y for the withheld material positions and q for the query index. For a path Z, edge E(t,i) = Z[t,i+1] − Z[t,i] for i from 0 through N−2. Lengths use Euclidean norms. For every final predicted edge e and corresponding predicted query edge a, require

* 0.48 ≤ ‖e‖ / ‖a‖ ≤ 1.85
* (e · a) / ‖a‖² ≥ 0.42

For each point the Euclidean distance between consecutive predicted frames must be at most 7 native pixels. These checks guard against collapse, reversal, excess stretch and jumps. They are benchmark constraints on the reconstructed tracks.

## Acceptance

RMS means square root of the arithmetic mean of the squares. Each clip contributes six scalar errors. Use float64 without intermediate rounding. All ranges below include both endpoints.

1. **Position** on a 256 × 256 reference grid. For all points and all frames except q, define e = 2(|P_x − Y_x| + |P_y − Y_y|). Report the mean e.
2. **Tolerance loss**. Over the same point-frame pairs and over r in {1,2,4} with equal weight, average the indicator e ≥ r. Equality counts as a miss.
3. **Velocity** in native pixels per frame. Over all points and t = 1 through T−1, take RMS of ‖(P[t] − P[t−1]) − (Y[t] − Y[t−1])‖, with each norm taken over xy only. Include both intervals touching q when they exist.
4. **Regional strain** in percentage points. For every start index i = 0 through N−6, let L(t,i) be the sum of the five consecutive edge lengths from i through i+4. For each path separately compute R(t,i) = 100(L(t,i)/L(0,i) − 1). Report RMS of R_P − R_Y over all starts and all frames.
5. **Longitudinal function** in percentage points. Replace L by the sum over the entire open polyline to obtain G(t), using the same frame-zero reference separately for each path. Also form three curves H_j(t) in exactly the same way on edge sets 0–9, 10–19 and 20–29, each relative to its own initial length. Report

   0.25 RMS(G_P − G_Y) + 0.25 |min G_P − min G_Y| + 0.50 RMS_j(min H_P,j − min H_Y,j).

   Each minimum is the signed minimum of its own curve over all frames. The first RMS is over time, the last over the three segments. Ties give identical minimum values and timing is unscored.

6. **Global strain rate** in percentage points per cycle. Let d(t) = G_P(t) − G_Y(t). Report (T−1) times the RMS of d(t) − d(t−1) over t = 1 through T−1.

Each of 12 regimes contains four clips. Compute the componentwise mean within each regime, then the unweighted mean of the 12 vectors. All six pooled errors and all five checks in every regime must pass. A ceiling is inclusive. Comparisons use the unrounded values.

| Error | Pooled ceiling | Every regime ceiling |
|---|---:|---:|
| Position | 1.15 | 1.42 |
| Tolerance loss | 0.185 | 0.255 |
| Velocity | 0.122 | 0.140 |
| Regional strain | 1.80 | Joint strain check |
| Longitudinal function | 0.815 | Joint strain check |
| Global strain rate | 2.68 | Joint rate check |

For each regime let V, R, F and A be its four-clip means for velocity, regional strain, longitudinal function and global strain rate respectively. The two joint checks use those means, before pooling across regimes.

* Joint strain check requires sqrt((R / 3.80)² + (F / 2.75)² + (V / 0.22)²) ≤ 1.
* Joint rate check requires sqrt(0.65 (V / 0.140)² + 0.35 (A / 3.80)²) ≤ 1.

The standalone ceiling on V also applies in every regime. Neither joint score enters the six pooled means.

Passing earns 1.0. Any failed check, exception or timeout earns 0.0. The whole verifier has 600 s, including a 560 s ceiling for the single worker processing all 48 clips. Keep total memory within 3 GiB. No GPU or downloads are required. The tiny `python3 smoke.py` example exercises the interface only and has smaller dimensions than the evaluation domain.
