# Rectified ultrasound tracking interface

## Installation and execution

Work in `/workspace` with Python 3, CPU only. Complete **both** the editable head in `transhead.py` and the tracker in `model_builder.py`. You may add local Python modules. The scanner includes `scan.py` and all bytes before the line `# === EDITABLE HEAD ===` in `transhead.py`. Keep these bytes and the marker line unchanged. The verifier checks those bytes and executes this scanner itself. Do not change the runner, substitute a separate entry point, or access verifier files, process state, future inputs, other cines' data, or external resources. Use deterministic inference. Seed any randomness. No training set is provided.

The verifier uses one Python worker with the workspace on its import path. It constructs a new `model_builder.ModelBuilder(initial)` for each batch. Its `head` must be a `transhead.TransHead` instance. Both constructors in the starter take `initial`, a NumPy float64 array of shape (B,2) containing exact frame-zero tips in millimetres. Keep these interfaces. For each received frame, including frame zero, the worker makes these calls in order.

1. `evidence = model.head.forward(search, template)` extracts image evidence using both scanner outputs. You choose its representation.
2. `model.track(evidence)` returns the estimates. The tracker and head may keep causal state within this batch.

Each row is a different, independent cine. Row order stays fixed through a batch. Reset everything between batches. No common motion, shared estimates or shared image statistics may be assumed. Hidden evaluation mixes 192 cines from 12 equally represented conditions into batches of 16. Smoke uses one short cine. The runner sends no label after initialization and releases the next frame only after receipt of the complete current prediction. Reserve stdout for the worker, send any diagnostics to stderr. Verification has a 600 s limit including scanner and startup. Keep total working memory within 3 GiB and use at most two CPU threads.

## Coordinates, clock and images

Each graded cine has 96 frames indexed t = 0 through 95 at exactly t/30 seconds. Time denotes the nominal acquisition instant. Motion blur can spread the echo around that instant. No skipped samples, history before zero or padding after the end. The two-frame forecast is for the instant (t+2)/30 seconds, including across a reversal. No interpolation or latency adjustment is applied by the scorer.

The strip is already rectified along the nominal in-plane needle guide. Pixel centres have column j increasing rightward along insertion and row i increasing downward transversely. Centre (i=0,j=0) is the origin. Coordinates are always ordered (x,y) = (0.35 j, 0.35 i) mm. The shaft approaches the distal tip from lower x. There is no world-coordinate transform to estimate. The reference is the continuous geometric tip, which can differ from a bright echo maximum. No rounding to pixels.

* `search` has shape (B,24,112). Each value is the scanner response at that pixel.
* `template` has shape (B,6,28). Entry [b,r,c] corresponds to the 4 by 4 block starting at (4r,4c), centred at (4r+1.5,4c+1.5) in row and column units. It contains the initial local template conditioned on descriptors from frames max(0,t−7) through t, inclusive. The bank starts empty before frame zero.
* Both arrays are NumPy float32 with display response in [0,1], brighter echoes larger. The fixed scanner operates independently on nonoverlapping blocks with no spatial padding, rotation or wrap. It exposes no image samples outside this field. Any internal padding, candidate tie handling or resampling is your choice. No image comparison or candidate matching enters scoring.

The input is synthetic log-display ultrasound of reciprocating fine needles. Conditions span near-linear strokes with rounded turns through smoother manual movements at roughly 1–3 cycles/s, with varying rate and excursion. Expect approximately 8–16 mm peak-to-peak travel, shorter strokes common at higher rates, centred near the middle of the strip. Initial phase and direction are unknown. Probe motion and small guide misalignment affect both coordinates. There can be gain changes, spatially correlated tissue speckle, extended bright interfaces, specular point clutter, reverberation, variable blur and contiguous frames of poor visibility. The distal return is usually compact on a scale of a few pixels. A weak shaft can persist when the tip fades. Neither artifact labels nor reliable visibility flags are supplied.

## Required output and hard limits

Return a real array convertible to float64 of exact shape (B,4). Each row is [current x, current y, future x, future y] in mm. Every entry must be finite. Both points must be inside the closed rectangle [0,38.85] × [0,8.05] mm (upper bounds computed as 111 and 23 times 0.35 in float64). No clipping by the verifier. Current frame zero must agree with initialization within 0.000001 mm Euclidean distance. Consecutive current markers may move at most 7 mm per frame and the lead marker may be at most 11 mm from its same-row current marker, each with additive tolerance 0.000001 mm. These are display continuity limits for this phantom. All limits apply even during signal loss and to the last two forecasts, which have no corresponding target. Any interface, scanner integrity, timing or hard-limit failure gives zero.

## Scoring

Within one condition, let q be the continuous reference point, p the current estimate and f the forecast. Define e(t) = p(t) − q(t), d(t) = ‖e(t)‖₂. All distances use the ordinary Euclidean norm in mm. Unless specified otherwise, take the arithmetic mean over the 16 cines and t = 1 through 95 together. Frame zero enters displacement and forecast calculations. No rows are suppressed based on visibility.

| Loss in mm | Condition statistic | Limit on mean of 12 statistics | Limit in every condition |
|---|---|---:|---:|
| Tip | mean d(t) | 0.532 | 0.758 |
| Tail | mean of the largest ceil(0.10 × 1520) distances d(t) | 2.390 | 3.760 |
| Displacement | square root of mean ‖e(t) − e(t−1)‖₂² | 0.600 | 0.820 |
| Forecast | square root of mean ‖f(t) − q(t+2)‖₂² over all cines and t = 0 through 93 | 1.610 | 2.115 |
| Transverse | 80th percentile of absolute y component of e(t) | 0.238 | 0.315 |

For the percentile, sort all 1520 values ascending, use zero-based rank 0.8 × 1519 and linearly interpolate the adjacent order statistics. Tail ranking counts multiplicities. Equal values straddling the cutoff are interchangeable. Pool each column of condition statistics with equal weights **after** taking each root or tail mean. Compare unrounded float64 results using inclusive upper bounds without extra tolerance. Reward is 1.0 only if all five pooled limits, all 60 condition limits and every hard requirement pass. Otherwise it is 0.0.
