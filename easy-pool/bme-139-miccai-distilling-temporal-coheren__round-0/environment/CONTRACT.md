# Calibration interface and acceptance criteria

## Scope

This is an offline engineering test on simulated B-mode prostate scans. Each independent case contains a calibration sweep and a different deployment sweep for the same scanner configuration. Calibration has no human labels. The frozen image model is represented by simulated activations. All reported limits apply to this phantom system only.

Implement both entry points in place. The verifier takes a clean snapshot of the eight supplied Python files under `src`. Both files below must differ from the starter. The other six must be byte-identical. Keep regular files at their original paths. Additional files are ignored. Put helpers in the two editable files and use installed libraries only. The only calls into submitted code are through `src.pipeline.calibrate`. There is no command-line submission or separate model file.

* `src/utils/ultrasound_flow.py` provides `register(images) -> flow`.
* `src/train.py` provides `repair(images, teacher, restored, features, flow) -> soft`.

The first call gets its own image copy. The second gets the original calibration inputs and a copy of the returned flow. The verifier uses the returned flow from the first call and soft masks from the second. Both are evaluated independently as well as through adaptation. No in-place edits to inputs affect grading.

## Coordinates, time and data

All arguments and results are finite native NumPy float32 arrays. The grader supplies contiguous inputs. Index order is time, optional channel, row, column. Calibration has T = 10 frames, H = 80 rows and W = 96 columns. Each pixel is 0.6 mm square. The top-left pixel center is (x,y) = (0,0). Centers have integer coordinates with x increasing rightward and y downward. Every frame occupies the whole rectangular aperture. There are no invalid or padded pixels. Frames are consecutive at 25 Hz, beginning at time zero. Use the entire calibration window in either direction. There is no wraparound, extrapolated time point or link across sweeps. Each case starts from scratch.

| Array | Shape | Meaning |
|---|---|---|
| images | T,H,W | Log-compressed scalar B-mode brightness in [0,1] |
| teacher | T,H,W | Frozen foreground logits at the original orientation |
| restored | T,H,W | Logits of the flipped view, already returned to the original grid |
| features | T,12,H,W | Signed unitless output-head activations on that grid |
| flow | T−1,2,H,W | Finite displacements, each component in [−24,24] pixels |
| soft | T,H,W | Corrected foreground probabilities in [0,1], including frame zero |

The outer pipeline receives flipped logits in flipped coordinates and reverses only the column index (x maps to W−1−x) before repair. Logits are natural log odds. Positive values mean foreground. Pair k connects frame k to frame k+1. The displacement is indexed on **frame k+1**. A pixel (x,y) there samples frame k at (x−flow[k,0,y,x], y−flow[k,1,y,x]). Thus tissue moving right has positive first component. All scalar and feature pulls used by the engine and evaluator are bilinear with border replication and aligned corner centers, as implemented by the supplied tensor sampler. No validity weighting or exclusion at borders. Full-resolution flow is never in normalized coordinates.

## Signal model

The synthetic gland is a smooth star-shaped, possibly lobulated cross-section spanning tens of pixels. Its material coordinates are shared across one sweep. Relative motion is smooth over the aperture and combines in-plane probe translation, rotation, compression, lateral expansion and broad axial bending. Motions can exceed a speckle cell between frames. The tissue does not tear. Image brightness is not conserved. A correlated complex scattering field has a time-varying independent component. Gain, depth attenuation, moving acoustic shadows, electronic noise and clipping affect the envelope. The capsule and exterior returns may add to the compressed envelope or modulate its amplitude. The gland tends to be darker than its surroundings. The capsule produces a narrow bright return near the true zero level. There may be a second, locally stronger, approximately parallel return several pixels **outside** the gland.

The ideal logit Z is a signed material radial distance in pixel units, positive inside. Specifically, in undeformed coordinates normalize each axis about the gland center by its nominal semi-axis. Z is the boundary radius minus the pixel radius at that normalized polar angle, multiplied by the geometric mean of the semi-axes in pixels. The center uses angle zero. Motion carries this scalar with the material. True occupancy is Z > 0 and the desired probability is sigmoid(Z), including 0.5 at zero.

The two observed views share substantial scanner error. Discrepancies include low-frequency persistent spatial bias, smooth frame-dependent drift and smaller spatially correlated residuals. Most of the logit error is representable by one linear combination of the supplied channels across both sweeps. These mixed channels contain both tissue-stable and changing responses, with small activation noise. There are no fixed channel semantics across cases. The second sweep changes anatomy, texture and motion while retaining the same response basis and calibration coefficients. Neither view supplies ground truth.

## End-to-end scoring

The shipped `src/engine.py`, `src/utils/util.py` and `src/utils/losses.py` are normative executable definitions of the fixed float32 adaptation operator. `adapt(images,teacher,restored,features,flow,soft)` starts from zero weights for every case. Its seven updates use only that calibration sweep. Threshold comparisons there are strict, the sorted index is zero-based floor(0.7 HW) per current frame with ties excluded from foreground, and the quarter-resolution pooling uses nonoverlapping 4 by 4 blocks starting at the upper left without padding. Nearest reduction takes the top-left sample of each block. Temporal terms span exactly the nine adjacent pairs.

On the separate eight-frame sweep, `deploy` gives each pixel the frozen logit plus the dot product of its 12 channels with the adapted weights. No calibration frames, flipped predictions or previous deployment frames enter this computation. The solver never sees this sweep. Let L be its deployed logit, P = sigmoid(L), M = (L > 0), G = (Z > 0). All band tests include equality. A band uses the true material logit in its own frame. A pull in an evaluation metric uses the **true** current-grid motion.

Each case gives five errors. A pixel mean or quantile pools all specified pixels across the indicated frames within that case. All axes are minimized.

| Error | Definition | Pooled ceiling | Every regime ceiling |
|---|---|---:|---:|
| Motion | Mean Euclidean norm in pixels of submitted minus true displacement at calibration current pixels with Z ≥ −5, frames 1 to 9 | 0.036 | 0.180 |
| Supervision | Mean absolute difference between soft and sigmoid(Z) on −3 ≤ Z ≤ 3 over all calibration frames | 0.0195 | 0.031 |
| Overlap | Arithmetic mean over deployment frames of the number of pixels in the symmetric difference of M and G divided by the sum of the two foreground counts | 0.0179 | 0.0230 |
| Flicker | Mean absolute difference between P and the pulled preceding P on −3 ≤ Z ≤ 3 in current deployment frames 1 to 7 | 0.0365 | 0.086 |
| Tail | Absolute difference between P and sigmoid(Z) on −3 ≤ Z ≤ 3 over all deployment frames, sorted ascending, zero-based element ceil(0.95 (N−1)) among N values | 0.167 | 0.214 |

The reference is nonempty in every frame. The grader uses float32 arrays and tensor operations, SciPy expit, NumPy means on these arrays, float64 ratios of counts and float64 means across cases and regimes. No score rounding or hidden tolerance. There are 16 regimes with eight cases each. Each regime score is the arithmetic mean of its cases. The pooled score is the arithmetic mean of the 16 regime scores. Every cell in both columns is an inclusive upper bound.

All of the following must also hold for **each** case.

* At every pixel of every calibration pair the determinant of the coordinate map (x−u,y−v) must lie in [0.55,1.55], where u and v are the two flow channels. This is (1−u_x)(1−v_y)−u_y v_x. Use unit-spacing centered differences in the interior and first-order one-sided differences on the corresponding outer edges, including corners.
* In every deployment frame the absolute value of the predicted foreground count divided by the true count minus one must be at most 0.10. The single-frame overlap error defined above must be at most 0.065.
* Both returns must satisfy the interface and be finite. All derived metrics must be finite. Any failure, exception or timeout gives zero. Passing all checks gives one.

## Execution

The CPU verifier runs offline with two CPUs and a 600 second total timeout. Stay below 3 GiB including the grader. A single isolated Python worker imports the snapshot, with one thread per numeric library and random seeds initialized to zero. Keep calls deterministic and independent. Use only the supplied arrays and libraries. Do not access external data, inspect the grader, modify fixed modules, use subprocesses, communicate across cases or write to the worker's binary output stream. The smoke script uses a smaller array purely for shape and type checks. It is not graded.
