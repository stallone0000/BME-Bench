# Endoscope burst reconstruction

## Acquisition

Each call contains seven synchronized global-shutter RGB-D pairs in acquisition order, indices 0 through 6 at equal time intervals (one interval is the time unit). There is no delay, rolling shutter, resampling between color and depth grids, or missing frame. Treat a call as one offline window. All seven observations are available before either output stage finishes. Each burst is a different rigid, opaque tissue patch with smooth folds, small protrusions and vascular texture. Geometry is single valued on anchor rays. The canonical map is the noise-free surface visible from camera 0, including where its sensor failed.

Images have H=48 rows and W=64 columns in evaluation. Coordinates (x,y) are column and row at integer pixel centers with (0,0) at the upper left. Camera coordinates point right, down and forward in a right-handed system. All distances are mm. Depth is positive camera Z. The given pinhole matrix K has zero skew, positive focal lengths in pixels and principal point (cx,cy). There is no lens distortion. A pixel has ray ((x-cx)/fx,(y-cy)/fy,1). The visible data end at the pixel centers on the border. There are no observations or implicit periodic extensions outside it.

World coordinates coincide with camera 0. Each homogeneous pose maps **world to camera** using column vectors, Xc = R Xw + t. The physical center is −Rᵀt. Frame 0 is the exact spatial, radiometric and depth calibration reference. It still has noise, missing depths, glints and outliers. The prior at each other index is a simultaneous coarse estimate in the same coordinates. Expect overlapping views, working distances of tens of mm, motion of several mm and several degrees, and odometry errors on the order of a millimeter and a degree.

The color target is diffuse linear RGB in the reference exposure, on [0,1]. Later frames may have different scalar gains and black levels. There is color noise, spatially localized additive reflection and clipping. A zero depth marks a missing measurement with possibly usable color. Remaining depths include noisy stereo estimates, spatial correlation, occasional gross errors and time-dependent smooth calibration errors in disparity, including field curvature. These errors can change over the image and between frames. There are no reliability masks or calibration labels. All valid target depths lie strictly between 18 and 65 mm.

## Submission

Modify both regular Python source files below. They are the only submission files copied to the evaluation directory. You may replace their helpers and share code between the two modules. Other pipeline code must remain byte-identical. The verifier rejects either untouched starter. The fixed engine lifts the observations and calls these functions once per burst, in order.

1. `tracking.track(cloud, normals, scale2, K, prior)` returns `(poses, state)`. Use a finite floating NumPy array of shape (7,4,4) for poses. State is any in-memory object for this burst.
2. `mapping.update(cloud, normals, scale2, K, poses, state)` returns a tuple `(final_poses, depth, rgb)`. Refinement of any pose except frame 0 is allowed.

Inputs are NumPy arrays. Treat them as read-only.

| Name | Shape and dtype | Contents |
|---|---|---|
| cloud | (7,H,W,6) float32 | Per-camera X,Y,Z,R,G,B, with XYZ zero at missing depth |
| normals | (7,H,W,3) float32 | Raw camera-space unit normals, defined below |
| scale2 | (7,H,W) float32 | Squared footprint in mm², (2Z/(fx+fy))² |
| K | (3,3) float64 | Intrinsics shared by all frames |
| prior | (7,4,4) float64 | World-to-camera odometry |

Final results must be finite floating NumPy arrays. Poses have shape (7,4,4), depth (H,W) and RGB (H,W,3). All pixels are required. Depth must be in [18,65] and every color in [0,1]. Each pose must have last row (0,0,0,1), Rᵀ and R mutual inverses (tested as RRᵀ = I), det R = +1 and each translation component in [−10,10]. The first pose must be identity. Equality tests on poses allow maximum absolute element error 1e−5. Each rotation entry must have absolute value ≤1.001. No trajectory alignment, scale fitting or exposure adjustment is applied in grading.

The evaluator runs Python 3 on two CPU cores, offline, in an unprivileged process in a temporary directory. Use only the inputs for the current burst and fixed installed packages. No external files, process inspection, evaluator access, changing pipeline functions, cross-burst inference, or writing to stdout (binary transport). Use stderr for diagnostics. Results must be deterministic. Repeating a burst in a new process or a different order must change no final array element by more than 1e−6. Allow for a total of 3 GiB including the evaluator and a 540 s worker deadline within a 550 s inner timeout for the entire suite. Smoke uses a smaller flat field solely to check imports, shapes and finiteness.

## Virtual inspection

The fixed `renderer.render` defines the scoring operator. The same hidden inspection pose and K are used for the submitted and clean anchor maps. Inspection pose is independent of the estimates, with each world-to-camera translation component within ±1 mm and rotation angle below 3 degrees. Its representation in the renderer is a scalar-first unit quaternion followed by translation. Scores use rows 6 through H−7 and columns 6 through W−7 inclusive, with no occlusion or outlier exclusions.

* As in `geometry.py`, lift each sample with its own Z. Normals are the normalized cross product of the increasing-row central point difference with the increasing-column central point difference. Each takes the next point minus the preceding point. Border normals are zero. The normalization divisor is the larger of length and 1e−12. For input normals, missing neighbors enter as zero points. No padding or additional masking is applied.
* Each anchor sample carries an oriented disc with its lifted center P and normal n transformed into the inspection camera. Its width is 0.65 times the anchor footprint (square root of scale2). Consider in-bounds pixels within two integer steps on both axes of the projected center rounded by floor(value+0.5). For a ray r keep a positive plane intersection z = (n·P)/(n·r) only for n·r < −0.05. Its opacity is 0.8 exp(−‖zr−P‖²/(2 width²)), retained only above 0.001.
* Sort intersections by increasing z, breaking equal depths by increasing row-major anchor index. Weight each opacity by the product of one minus each preceding opacity. The sum of weights must be ≥0.1 at every scored pixel in the submitted rendering. Output the weighted mean of intersection depth, transformed normal and RGB. Normalize the mean normal with divisor at least 1e−12. Lifting, footprint, normal construction and pose transformation use the supplied float32 operators, with subsequent intersection and aggregation in float64. Final submitted arrays are converted to float64 before scoring.

## Decision

Each burst yields five errors. Angles are in degrees, with arccos arguments clipped to [−1,1]. Stars indicate hidden truth. Pose means exclude frame 0. Image errors compare the two inspection renderings on the crop above.

* Position is the arithmetic mean of ‖−Rᵀt + R*ᵀt*‖₂ over frames 1–6.
* Rotation is the arithmetic mean of arccos((trace(R R*ᵀ)−1)/2) over frames 1–6.
* Depth is the square root of mean squared Z difference over pixels.
* Normal is the arithmetic mean of arccos(n·n*) over pixels.
* Color is the square root of mean squared intensity difference over all pixels and all three channels together.

There are 12 acquisition regimes of seven independent bursts each. Three additional unscored bursts must pass the same interface, physical and coverage checks. Each regime score is the arithmetic mean of its seven burst errors on that axis. The pooled score averages all 12 regime scores equally. No rounding precedes comparisons. Reward is 1.0 only for complete execution satisfying all interface and physical checks and every upper bound below, including each individual regime. Otherwise reward is 0.0.

| Error | Pooled maximum | Any regime maximum |
|---|---:|---:|
| Position (mm) | 0.165 | 0.235 |
| Rotation (degrees) | 0.21 | 0.295 |
| Depth (mm) | 0.0478 | 0.076 |
| Normal (degrees) | 1.06 | 1.36 |
| Color | 0.00514 | 0.00662 |
