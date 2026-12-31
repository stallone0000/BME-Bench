# Endoscope burst reconstruction

## Acquisition

Each call contains seven synchronized RGB-D pairs, indices 0 through 6 in acquisition order. This is an offline window. Color and depth at a pixel share one exposure time and camera ray. Frame 0 is a stationary reference. Later frames use a top-to-bottom rolling shutter with negligible exposure duration per row. There are no dropped frames. Each burst observes a different rigid, opaque tissue patch with smooth folds, small protrusions and vascular texture. The surface is single valued on anchor rays. The target map covers the noise-free view from camera 0, including where its sensor failed.

Images have H=48 rows and W=64 columns in evaluation. Coordinates (x,y) are column and row at integer pixel centers with (0,0) at the upper left. Camera coordinates point right, down and forward in a right-handed system. All distances are mm. Depth is positive camera Z. The given pinhole matrix K has zero skew, positive focal lengths in pixels (50 ≤ fx ≤ 60 and 0.98 ≤ fy/fx ≤ 1.02) and principal point (cx,cy) within 1.5 pixels of image center on each axis. There is no lens distortion. A pixel has ray ((x-cx)/fx,(y-cy)/fy,1). The visible data end at the pixel centers on the border. There are no observations or implicit periodic extensions outside it.

World coordinates coincide with camera 0. Each homogeneous pose maps **world to camera** at the midpoint of readout using column vectors. For a world point X and row y, define

    s = 2 y / (H−1) − 1
    qᵢ(s) = s aᵢ + s² bᵢ
    Xc = Rᵢ X + tᵢ + qᵢ(s).

The physical center is −Rᵢᵀ(tᵢ + qᵢ(s)). Orientation is constant within a frame. The row displacement q is expressed in camera coordinates in mm. Neither a nor b is a world-space velocity. Row time is continuous, including the midpoint between the two central rows. The measured Z and lifted XYZ use the instantaneous camera coordinates. Frame 0 has R = I and t = a = b = 0. The other odometry poses are coarse **midpoint** estimates. Expect overlapping views, motion of several mm and degrees between the first and last frames, and odometry errors on the order of a millimeter and a degree. Readout motion can vary abruptly from frame to frame. Individual true components of a and b have magnitudes at most 1.0 and 0.53 mm respectively.

Frame 0 is the exact depth and radiometric calibration reference. It still has noise, missing depths, glints and outliers. The color target is diffuse linear RGB in the reference exposure on [0,1]. In later frames diffuse color is multiplied by positive per-channel gains and a shared spatial illumination field, then shifted by a scalar black level. The log spatial field is a quadratic in image coordinates with possible saturation at the ends of its range. The illumination pattern and white balance can switch abruptly. Color includes spatially localized additive reflections and sensor noise before clipping to [0,1]. Zero Z marks a missing depth with possibly usable color. Valid inlier stereo measurements have additive noise in inverse Z, including spatial correlation, and a time-varying additive inverse-depth error field of degree at most two in pixel coordinates. Gross errors can occur in clusters. There are no reliability masks, motion coefficients or calibration labels in the input. True depths lie strictly between 18 and 65 mm.

## Submission

Modify both regular Python source files below. They are the only submission files copied to the evaluation directory. You may replace their helpers and share code between the two modules. Keep engine.py, geometry.py, renderer.py, smoke.py and CONTRACT.md byte-identical. The verifier rejects either untouched starter. The fixed engine lifts the observations and calls these functions once per burst, in order.

1. `tracking.track(cloud, normals, scale2, K, prior)` returns `(poses, state)`. Use a finite floating NumPy array of shape (7,4,4) for poses. State is any in-memory object for this burst.
2. `mapping.update(cloud, normals, scale2, K, poses, state)` returns a tuple `(final_poses, depth, rgb, scan)`. A three-item tuple omitting scan declares zero readout motion and receives the same scoring. Refinement of any pose except frame 0 is allowed.

Inputs are NumPy arrays. Treat them as read-only.

| Name | Shape and dtype | Contents |
|---|---|---|
| cloud | (7,H,W,6) float32 | Per-camera X,Y,Z,R,G,B, with XYZ zero at missing depth |
| normals | (7,H,W,3) float32 | Instantaneous camera samples used as a common grid for raw normals, defined below |
| scale2 | (7,H,W) float32 | Squared footprint in mm², (2Z/(fx+fy))² |
| K | (3,3) float64 | Intrinsics shared by all frames |
| prior | (7,4,4) float64 | World-to-camera odometry |

Final results must be finite floating NumPy arrays. Poses have shape (7,4,4), depth (H,W) and RGB (H,W,3). The scan array has shape (7,2,3), with scan[i,0] = aᵢ and scan[i,1] = bᵢ. Frame-zero scan coefficients must be zero within 1e−5 per entry. Each coefficient component must lie in [−2,2]. To keep the moving projection from overtaking the scan, require ‖aᵢ + 2s bᵢ‖₂ ≤ 4 mm per unit of s at both s = −1 and s = 1 in every frame. This bounds the speed throughout the readout. All pixels are required. Depth must be in [18,65] and every color in [0,1]. Each pose must have last row (0,0,0,1), Rᵀ and R mutual inverses (tested as RRᵀ = I), det R = +1 and each translation component in [−10,10]. The first pose must be identity. Equality tests on poses allow maximum absolute element error 1e−5. Each rotation entry must have absolute value ≤1.001. No trajectory alignment, scale fitting or exposure adjustment is applied in grading.

The evaluator runs Python 3 on two CPU cores, offline, in an unprivileged process in a temporary directory. Use only the inputs for the current burst and fixed installed packages. No external files, process inspection, evaluator access, changing pipeline functions, cross-burst inference, or writing to stdout (binary transport). Use stderr for diagnostics. Results must be deterministic. Repeating a burst in a new process or a different order must change no final array element by more than 1e−6. The sum of the peak worker RSS (maximum across workers) and peak grader RSS must be ≤3072 MiB. The entire suite, including fixture generation, scoring and a reverse-order repeat of four scored bursts in a second process, has a 540 s deadline within a 550 s timeout. The external verifier allowance is 600 s. Smoke uses a smaller flat field solely to check imports, shapes and finiteness.

## Virtual inspection

The fixed `renderer.render` defines the scoring operator. Inspection uses a stationary global shutter. The same hidden inspection pose and K are used for the submitted and clean anchor maps. Inspection pose is independent of the estimates, with each world-to-camera translation component within ±1 mm and rotation angle below 3 degrees. Its representation in the renderer is a scalar-first unit quaternion followed by translation. Scores use rows 6 through H−7 and columns 6 through W−7 inclusive, with no occlusion or outlier exclusions.

* As in `geometry.py`, lift each sample with its own Z. Normals are the normalized cross product of the increasing-row central point difference with the increasing-column central point difference. Each takes the next point minus the preceding point. Border normals are zero. The normalization divisor is the larger of length and 1e−12. For input normals, missing neighbors enter as zero points. No padding or additional masking is applied.
* Each anchor sample carries an oriented disc with its lifted center P and normal n transformed into the inspection camera. Its width is 0.65 times the anchor footprint (square root of scale2). Consider in-bounds pixels within two integer steps on both axes of the projected center rounded by floor(value+0.5). For a ray r keep a positive plane intersection z = (n·P)/(n·r) only for n·r < −0.05. Its opacity is 0.8 exp(−‖zr−P‖²/(2 width²)), retained only above 0.001.
* Sort intersections by increasing z, breaking equal depths by increasing row-major anchor index. Weight each opacity by the product of one minus each preceding opacity. The sum of weights must be ≥0.1 at every scored pixel in the submitted rendering. Output the weighted mean of intersection depth, transformed normal and RGB. Normalize the mean normal with divisor at least 1e−12. Lifting, footprint, normal construction and pose transformation use the supplied float32 operators, with subsequent intersection and aggregation in float64. Final submitted arrays are converted to float64 before scoring.

## Decision

Each burst yields six errors. Angles are in degrees, with arccos arguments clipped to [−1,1]. Stars indicate hidden truth. Pose and readout means exclude frame 0. Image errors compare the two inspection renderings on the crop above.

* Readout is the arithmetic mean of ‖qᵢ(s) − qᵢ*(s)‖₂ over all H integer rows in frames 1–6, weighting every row and frame equally.
* Position is the arithmetic mean of ‖−Rᵀt + R*ᵀt*‖₂ over frames 1–6.
* Rotation is the arithmetic mean of arccos((trace(R R*ᵀ)−1)/2) over frames 1–6.
* Depth is the square root of mean squared Z difference over pixels.
* Normal is the arithmetic mean of arccos(n·n*) over pixels.
* Color is the square root of mean squared intensity difference over all pixels and all three channels together.

There are six acquisition regimes of sixteen independent bursts each. A regime represents one acquisition problem and contains equal numbers of bursts from two related stress profiles. Three additional unscored bursts must pass the same interface, physical and coverage checks. Each regime score is the arithmetic mean of its sixteen burst errors on that axis. The pooled score averages all six regime scores equally. No rounding precedes comparisons. After four or more complete regimes the verifier can stop scoring additional regimes if the sum of completed regime means on any axis divided by six already exceeds its pooled maximum. Unmeasured errors cannot be negative. Reward is 1.0 only for complete execution satisfying all interface and physical checks and every upper bound below, including each individual regime. Otherwise reward is 0.0.

| Error | Pooled maximum | Any regime maximum |
|---|---:|---:|
| Readout (mm) | 0.0575 | 0.067 |
| Position (mm) | 0.204 | 0.24 |
| Rotation (degrees) | 0.303 | 0.35 |
| Depth (mm) | 0.032 | 0.0415 |
| Normal (degrees) | 0.975 | 1.145 |
| Color | 0.00475 | 0.00515 |
