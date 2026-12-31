# Streaming contour engine

## Scope and clock

Each independent study is a simulated mid-ventricular short-axis magnitude MR sequence. The ventricular blood pool and its outer envelope are star-shaped around a supplied tracking origin. The wall is the region between them. Papillary structures inside the smooth endocardial envelope count as cavity. Geometry is defined on the supplied polar grid. There is no separate registration transform or correction for scan-plane movement in the score.

* There are 33 frames indexed 0 through 32, one every 50 ms. Time increases with the index. A synchronized cardiac phase in cycles increases modulo one, with zero near end diastole. The cadence is approximately 16 frames per cycle and varies within a study. The phase is a float32 sample in [0,1] with 1 equivalent to 0. Similar phase does not imply identical anatomy.
* Frame zero has an exact float32 two-contour prompt. It is committed with logit 10 by the engine. The next 32 frames have rough automated proposals only. No corrections arrive. A study begins with an empty bank. There is no carryover, warm-up outside the study, missing frame, lookahead, or revision of earlier estimates.
* For angular index j = 0,...,47 the ray points at angle 2πj/48 measured clockwise from image right, with image y increasing downwards. Angular indices wrap. Each radius sample k = 0,...,47 is centered at k mm from the current tracking origin. Samples are in the same convention at every frame. Radial indices never wrap. There is no additional half-pixel offset.
* The blood pool is generally bright relative to myocardium. Outside the wall the signal can be darker or brighter than myocardium, even on different rays of one frame. Further interfaces may occur at varying distances. Receive gain can change along a ray as well as across rays and frames. Expect regional variations in wall thickening, residual center motion, slice migration, localized signal loss, spatial gain changes, magnitude noise, blur, motion ghosts and intracavitary dark tissue. Image intensity is nonnegative in arbitrary units, typically around 0 to 1, with no clipping at 1. Proposals can have correlated biases across angles, time and surfaces, may be out of order and need not obey the output constraints. The mean wall area can change during contraction and with scan-plane motion. No particular proposal error distribution is guaranteed.

## Integration

Edit only between the single `# BEGIN EDIT` and `# END EDIT` lines of each of `adapter.py` and `bank.py`. Keep the markers. Implement the decoder and customize the memory policy. Helpers and installed library imports may go inside these regions. The grader checks the fixed source and runs these two modules with the supplied `stream.py` in a clean directory. No other submitted files are loaded. Use deterministic CPU computation, at most two threads and 3 GiB total working memory including the engine. The full verifier has 600 seconds. The base includes Python 3, NumPy, SciPy and PyTorch.

The hooks must be pure functions of their arguments. Only the engine maintains study state. Fixed constants and data-independent tables are fine. Do not keep input-dependent state outside the bank, change the engine or its dependencies, use side channels, access the verifier, read or write files or streams, or start other processes. The engine owns standard input and output. No training or external data. The hooks run in inference mode.

## Arguments

All image, proposal and stored contour arrays passed to hooks are NumPy float32. Treat them as read-only. Integer `t` is the frame index and `phase` is the current phase as a Python float. `hint` and all contours have shape (2,48) in mm with inner radii first, outer second, each in increasing j order.

`features` has shape (3,48,48) in channel, angle, radius order. Channel 0 is the raw current acquisition. Channel 1 is a locally filtered normalized brightness feature. Channel 2 is its signed temporal change (current minus preceding). The supplied `encode` and `make_filter` define these features exactly. The fixed block uses the previous and current acquisitions, repeating the current at frame zero. It uses one wrapped angular halo on each side, zero convolution padding in radius and time, and returns the current plane. No padding or interpolation is applied by the scorer.

A `history` is a list of tuples `(frame_index, phase, contours, logit)`. A logit is a scalar reliability score, larger meaning more reliable. It is an internal control signal with no separate calibration metric. The bank contains at most eight entries in insertion order, oldest first. Each stored contour is the actual output for that frame. The decoder receives only the selected entries. At frame t the newest possible entry is t−1. A rejected write leaves no entry for that time. Time does not wrap when phase does.

## Hooks on each frame after zero

1. `bank.rank(t, phase, features, hint, history, scores)` receives the whole preceding bank. `scores` is the supplied read affinity, a float32 vector aligned with history. Return a finite real vector of length len(history), convertible to float64. The engine reads up to three entries in descending returned order, earlier bank index first on ties.
2. `adapter.decode(t, phase, features, hint, history)` receives those entries in read order. Return `(contours, logit)` with real numeric contours convertible to float32 and one finite scalar in [−10,10]. No rounding to pixels is required. The engine converts both to float32 before storage. Contours and their scores must be available immediately for this frame.
3. Until full, the bank appends the new entry. When full, `bank.eviction(t, phase, contours, logit, history, similarity)` receives the current output, the entire pre-write bank and a float32 vector of contour affinities in that bank order. Return `(priority, bid)`, a finite length-eight real vector and a finite real scalar, convertible to float64. The first maximum priority selects one incumbent. A bid strictly greater than that incumbent's stored logit removes it and appends the current entry with the decoder's logit. Otherwise the bank is unchanged. The bid is never stored. This write cannot affect the current read.

The starter provides default policy bodies. Both affinity vectors are computed by the fixed sections of `bank.py`. `python3 smoke.py` checks calls and shapes only.

## Hard geometry

After conversion to float32 every radius must be finite and in [4,43] mm. Outer minus inner must be at least 2 mm on every ray. Each surface's absolute radial jump between successive rays, including 47 to 0, must be at most 4 mm. These checks cover all frames including the prompt. The scorer uses float64 on the converted values, with no extra tolerance. Nested positive sector radii represent one connected cavity and one continuous surrounding annulus. There is no rasterization, gap filling, postprocessing or score-time alignment.

## Acceptance

For each scored frame let a,b be predicted inner and outer radii and x,y be the corresponding reference radii. Each sample is constant over its angular sector of width 2π/48 centered on the ray (lower angle inclusive, upper exclusive, modulo 2π). The cavity extends from zero up to the inner radius, the wall from the inner radius up to the outer radius, upper endpoints exclusive. Write S(z) = (π/48) sum over the 48 entries of z. Areas in mm² are C = S(a²), W = S(b² − a²), C* = S(x²), W* = S(y² − x²). Powers, minimum and maximum inside S are elementwise. The wall intersection area is I = S(max(0,min(b²,y²) − max(a²,x²))).

| Loss (lower is better) | Per-frame value | Pooled ceiling | Regimes 0–10 each | Regime 11 |
|---|---|---:|---:|---:|
| Wall Dice loss | 1 − 2I/(W + W*) | 0.02285 | 0.033 | 0.047 |
| Tail distance (mm) | Mean of the largest 10 of the 96 absolute radius errors over both surfaces | 0.51 | 0.73 | 1.2 |
| Cavity area | Absolute value of C/C* − 1 | 0.008 | 0.011 | 0.014 |
| Wall area | Absolute value of W/W* − 1 | 0.0199 | 0.045 | 0.048 |
| Motion (mm per frame) | Mean over both surfaces and all rays of the absolute difference between predicted and true one-frame radial displacements, each displacement being current radius minus previous radius | 0.127 | 0.173 | 0.16 |

The motion term uses the immediately preceding frame, including frame 0 for frame 1. It compares radii in the supplied tracking coordinates with no extra phase or time scaling. Reference radii at every frame, including frame 0, are continuous float64 values. Use the float32 prompt as the initial prediction. Evaluate all losses in float64 after promoting the float32 predictions. The largest-ten mean counts repeated values separately, so ordering within ties has no effect.

There are 12 hidden acquisition and anatomy regimes, each with 10 independent studies. Indices are fixed by acquisition group before scoring. Regime 11 is a compound stress group. No regime identifier is supplied to the hooks. Take the arithmetic mean over all 320 scored frames in each regime separately, then the unweighted mean of the 12 regime means for each pooled loss. Use unrounded values. All five pooled means and all 60 regime means must be at or below their respective ceilings. Reward is 1.0 only if the integration, complete execution, geometry and quantitative checks all pass. Otherwise it is 0.0.
