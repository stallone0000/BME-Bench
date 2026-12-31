# Signal recovery and coherent assessment

## Execution

Use Python 3 in `/workspace`. Extend the two supplied classes, preserving their existing interfaces. Local Python helpers in the same directory are allowed. The grader imports both modules from this directory and calls the methods below on new class instances for each subject, in the same isolated worker process. The working directory may differ from the module directory. No command line entry point or output files are used. Leave stdout for the binary transport. Use stderr for diagnostics. Only the returned arrays count.

Use only the current subject's inputs and the supplied model. Do not exchange data across subjects, depend on case order, read grading files, alter the runtime or attempt to infer hidden seeds. Use deterministic CPU computation, at most two threads, no network and no external data. The complete grading run including imports, data generation and network evaluation has a 550 s process limit inside the 600 s verifier budget. Keep total memory under 3 GiB. The frozen model and weights are checked byte for byte. The grader uses pristine copies of the original standardization and hierarchy operations for evaluation.

## Recording

`FoldStandardizer().restore(stride, walk)` receives two NumPy float64 arrays and returns a floating NumPy array of shape (600, 36). The instance is initially unfitted. All outputs are evaluated as float64. Inputs are independent recordings of the same synthetic subject.

* `stride` has shape (100, 36). This clean reference covers one complete left-to-left stride at one stride per second. Row i has phase i/100, with the next cycle's first sample excluded. Phase zero is the reference cycle origin. Exact contact times vary. The two feet are roughly half a cycle apart. The reference can already contain persistent asymmetry.
* `walk` has shape (600, 36). Row i is at i/100 seconds since a new start with unknown phase. All channels are synchronous, including during packet loss. Lost entries are NaN and retain their clock positions. No other value is a sentinel. The full walk is available before reconstruction. No wrap, padding or additional observations exist at either end of this walk.
* Output row i estimates the clean field sample at that same instant in the original mounting coordinates. Return every row, including missing intervals and endpoints. No time shifts, phase resampling of the output, per-window normalization of the output, or omitted samples. Absolute component values must be at most 200 in their native units. All outputs must be finite.

Column blocks 0–8, 9–17, 18–26 and 27–35 are head, lower back, left foot and right foot. In each block, local columns 0–2 are acceleration including gravity A, 3–5 are gravity-free acceleration L, and 6–8 are angular velocity W. Vectors are XYZ in that order. The calibrated housing frame at neutral posture has X forward, Y left and Z up. It moves with its segment. Angular velocity follows the right-hand rule in rad/s. Both accelerations are in m/s². The accelerometer includes an upward 9.81 m/s² contribution in an upright stationary frame. The clean vector G = A − L is that contribution in current local coordinates. At every site and time the returned Euclidean length of G must differ from 9.81 by at most 0.0001.

The latent field walk can differ from calibration in phase progression, left/right timing, motion amplitude, impact strength and tremor. Stride rates stay within 0.5–1.6 Hz. Site-specific mounting changes rotate all three vectors together relative to the calibration frame. Rotations can vary over time, including slips, and remain below 0.8 rad from nominal. Clean signals describe motion under the nominal mount. Measurement bias, noise and transient motion artifacts can affect the three vectors differently. Missing spans can cover one triad or the whole site, including at the ends. There is no promise of one permanently reliable channel or of clean samples outside gaps. Each assessment uses a new subject. No patient labels are needed.

## Frozen assessment

The grader evaluates both the returned signal and the hidden clean walk with `model.evaluate(model.frozen(), stride, signal)`. This fits the original channel scaler on the 100 calibration samples only. It uses population standard deviation and standard scaler handling for constant channels. There are five windows, ordered by starts 0, 100, 200, 300, 400. Each contains exactly 200 consecutive rows including its start. No tail padding. The model uses float32 in evaluation mode. Weights in `weights.f32` are little-endian floating state in model order. This calibration convention defines the engineering reference for this task.

`HierarchyConsistencyLoss().reconcile(heads)` receives the outputs for the returned walk as a dictionary of NumPy float64 arrays. Rows follow window order. Classification arrays are logits. Regression arrays are raw scalar predictions on the network's own scale, with no clipping or further link function.

| Key | Width | Meaning in column order |
|---|---:|---|
| binary | 2 | healthy, pathological |
| coarse | 3 | healthy, neurological, orthopedic |
| fine | 8 | healthy, CVA, PD, CIPN, RIL, KOA, HOA, ACL |
| regression | 1 | gait deviation index |
| vga_class | 5 | visual assessment levels 0 through 4 |
| vga_regression | 1 | visual assessment score |
| gender | 2 | two demographic classes in stored order |
| age | 1 | age score |
| tug | 1 | timed mobility score |
| neuro_fine | 4 | CVA, PD, CIPN, RIL |

Return three floating NumPy arrays in order, shapes (5,2), (5,3) and (5,8). Each row must contain finite probabilities in [0,1] with absolute sum error at most 1e-7. The first fine column maps to healthy, columns 1–4 to neurological and columns 5–7 to orthopedic (zero-based inclusive). Both nonhealthy groups map to pathological. For every window each returned parent probability must equal the sum of its children within 1e-7 absolute error. In addition, the supplied `HierarchyConsistencyLoss(1.).double()` on the natural log of each returned array plus 1e-12 inside the logarithm must be at most 1e-7 over the five rows. Auxiliary heads do not belong to this tree and are scored directly. No discrete class selection, tie break or rounding is used.

## Error measures

Each quantity below is calculated per subject against the corresponding hidden clean field recording. Means include every element on the specified axes with equal weight, regardless of visibility.

* **L** is mean absolute component error in gravity-free acceleration over all times, sites and axes, in m/s².
* **W** is mean absolute component error in angular velocity over all times, sites and axes, in rad/s.
* **G** is mean absolute component error in G over all times, sites and axes, in m/s².
* **D** is mean absolute component error in consecutive differences of L for both feet only. Use sample i+1 minus sample i for i = 0 through 598 without dividing by the time step, in m/s².
* **H** is the mean of ten head errors. For a classification head the error per window is half the sum of absolute probability differences across its columns. The target is always the row-wise softmax of the clean logits, before any reconciliation. The prediction is the returned probability row for each of the three tree heads and the row-wise softmax of the restored signal's logits for the other three. Clean heads may disagree. For each regression head use absolute difference between raw scalar outputs. Average the five windows equally within each head.

## Decision

There are 12 hidden conditions with 24 independent subjects each. The same five ceilings apply separately to each condition. The calling interface provides no condition ID. For each metric take the mean across subjects within each condition, then average the 12 means for the pooled value. The pooled value and **every** condition mean must each be at or below the corresponding limits. Comparisons use unrounded float64 scores. Any failed gate, invalid return, execution error or timeout gives zero. Passing all gates gives one.

| Limit | L | W | G | D | H |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.191 | 0.062 | 0.056 | 0.076 | 0.0338 |
| Each condition | 0.238 | 0.0765 | 0.0694 | 0.103 | 0.03865 |
