# Offline metric reconstruction contract

## Acquisition

Each call receives a new independent clip. The scored clips have 64 frames sampled at 25 Hz, with frame 0 at time zero. All observations at index i are simultaneous. The whole clip is available. There is no padding, time wrap, or inter-clip history. The three-frame smoke example checks shapes only.

The primary image is an undistorted crop. Coordinates (u,v) are column then row in pixels. Integer coordinates are pixel centers, starting at (0,0) in the top left. Camera axes are right, down and forward, with origin at the optical center. The principal point is (47.5,39.5), both focal lengths are 170 pixels and skew is zero. Depth means camera z in mm. A point at depth z has coordinates z times ((u−47.5)/170, (v−39.5)/170, 1). All measurements and estimates use the current camera frame.

The input c is a dictionary of read-only NumPy arrays. T is clip length. All floating arrays are float64 except depth. Zero in depth, ranges or gauge means missing. No NaNs are supplied.

| Key | Shape | Meaning |
|---|---|---|
| depth | T × 80 × 96 | float32 stereo depth in [0,80] mm |
| mask | T × 80 × 96 | uint8 labels 0 tissue, 1 knife, 2 other instrument, 10 ignored |
| tip | T × 2 | tracked knife tip (u,v) |
| shaft | T × 2 | tracked proximal endpoint of the visible blade (u,v) |
| anchors | T × 8 × 2 | primary projections of the tissue landmarks, including tracked locations under occlusion |
| ranges | T × 8 | raw side-camera Euclidean tip-to-landmark distances in nominal mm in [0,20], column j matches anchor j of that frame |
| gauge | T | side-camera measurement in the same nominal units of a rigid 9.20 mm reference segment |

The side camera has a common positive, drifting range scale for each frame. Gauge and ranges have separate measurement errors. A range refers to the actual tissue surface at its fractional projection, independent of how that location is labeled in the primary view. No side-camera pose is supplied. All landmarks and rings lie inside the crop. Landmark indices do not guarantee identity across time.

## Phantom and uncertainty

The local ground truth is quadratic axial tissue depth in image coordinates with time-varying slopes and curvature. Define x=(u−tip_u)/16 and y=(v−tip_v)/16. The six coefficients, in mm, multiply (1,x,y,x²,xy,y²) in this order. This model describes tissue even behind occlusions. Projected blade position s is the signed orthogonal projection of a pixel onto the directed line from tip to shaft divided by the projected segment length, so tip is 0 and shaft is 1. Depth is constant across each transverse section in the clean knife image. The axial profile has a smooth long shaft with mild quadratic bow and a localized rounded bend near the tip. The bend approaches its shaft offset exponentially with characteristic length around one eighth of the visible segment. Its magnitude and sign vary and the characteristic length is unknown. Scored station depths are continuous centerline values at exactly s = (0, 0.08, 0.2, 0.4, 0.7, 1). The mask is rasterized and need not contain the exact tip.

The phantom covers working distances of roughly 30–43 mm at the tissue center and repeated touch, lift and return. Contact is a zero gap to the reference plane defined below. Motion can have a kink at touch or release. Orientation, curvature and blade shape change smoothly. Frame errors include submillimeter stereo noise, patchy mismatches, random invalid pixels, correlated offset and tilt errors on tissue, a separate drifting axial offset on the instrument, and loss of distal depth. Side measurements may have gross errors and contiguous outages. Clean measurements dominate over the clip, with some valid gauge, side and blade observations in every clip. Each scored clip contains both near and far frames, including exact contacts and clearances of at least 1.5 mm. All frames count, including outages. No empirical labels, hidden parameters or clean map are inputs.

## Required integration

Use the installed CPU Python environment, including NumPy and SciPy. Edit only below the marker in prepare.py, plus fusion.py and optional helper modules in /workspace. Preserve the fixed prefix byte for byte, including its final blank lines. Calls use a fresh isolated Python interpreter for the suite with /workspace on the import path. Use no external data, network, test access, process manipulation or persistent clip state. Do not modify the runner, monkey-patch the fixed code, print to stdout or mutate input arrays. Standalone entry points are ignored.

* `prepare.restore(c)` returns a pair of finite real floating arrays, coefficients (T,6) in the stated basis and corrected ranges (T,8) in mm. Use zero for an unavailable or rejected measurement. Positive entries feed the fixed geometric operator.
* The unchanged `prepare.reconstruct(c)` renders the polynomial on the integer grid and calls `distance_targets` on every frame. Its internal zero state enables candidate generation on all frames. It carries no interaction label.
* `fusion.profile(c, coeff, ranges, rows)` receives those same arrays and a list of T records. Return finite floating axial station depths of shape (T,6). The runner concatenates coefficients and station depths in this order. Missing estimates and abstentions are invalid.

Each record includes the frame index, camera-facing unit normal, axial ray-plane intercept, and projection factor (negative dot product of the normal with the depth-one tip ray). The per-anchor list d_perp_mm contains candidate perpendicular gaps in mm or None, with flags d_perp_valid. n_used counts accepted candidates. d_perp_frame is a weighted median candidate or None. These diagnostics are conditional on the estimated surface and ranges. Multiple ray locations can be feasible, and an accepted candidate can still be incorrect. Their exact conventions are in the fixed source. No candidate list is ground truth.

## Geometry and evaluation

Both reference and submitted surfaces use the following measurement definition. Sample 16 angles 2πj/16, j=0 through 15, counterclockwise in numerical (u,v) coordinates starting at positive u, at each of 6 and 16 pixels from the unrounded tip. Evaluate depth by bilinear interpolation of the integer raster. Drop samples with nonpositive depth or bilinearly interpolated nonzero-label indicator at least 0.001. All interpolation neighborhoods are inside the crop. There is no extrapolation. At least six samples and a unique least-squares plane are required. Fit the plane through the centroid of the unprojected samples with minimum summed squared perpendicular distance, orienting the unit normal toward negative z. The grader independently evaluates this geometry in float64. For axial tip depth z, reported gap is (intercept − z) times projection, positive on the camera side. The reference gap uses the clean tissue and clean tip. The reference normal comes from the same masked rings. Neither gap is an axial median difference.

Use e = reported gap minus reference gap. For each clip compute the following five errors. RMS is the square root of the unweighted mean of squares. Means include every indicated index with equal weight.

| Error | Definition | Pooled ceiling | Every regime |
|---|---|---:|---:|
| Near (mm) | RMS of e where clean gap ≤ 0.5 mm | 0.079 | 0.099 |
| Far (mm) | RMS of e where clean gap > 0.5 mm | 0.071 | 0.089 |
| Shape (mm) | For each frame take the six signed station errors (estimate minus clean). Subtract the mean error of the last three stations from each of the first three. Mean absolute value over frames and those first three stations | 0.048 | 0.063 |
| Normal (degrees) | Mean arccosine of the unit-normal dot product clipped to [−1,1], converted to degrees | 0.650 | 0.710 |
| Motion (mm/frame) | RMS of e[i]−e[i−1] for i=1 through T−1 | 0.061 | 0.077 |

Each of 12 regimes is the arithmetic mean of its 14 clip error vectors. The pooled result is the arithmetic mean of those 12 vectors. Compare unrounded float64 values with inclusive ceilings. All five pooled and all 60 individual comparisons must pass.

The following additional bounds hold for **every frame**. All endpoints are inclusive unless specified.

* The constant coefficient must be in [15,60] mm. Other coefficients have absolute value at most 10 mm. Every blade station must be in [10,65] mm, with absolute depth difference at most 4 mm between neighboring stations in the specified order.
* Projection must be at least 0.35. Reported gap must lie in [−0.0000001,6] mm, allowing numerical roundoff at zero.
* On exact contact (clean gap zero) reported gap must be at most 1.04 mm. With clean gap at least 1.5 mm reported gap must be strictly greater than 0.5 mm.

Reward is 1.0 only for successful execution through the required modules with valid geometry, all physical checks and all ceilings satisfied. Any failure gives 0.0. No speed ranking applies. The verifier budget for the entire suite is 600 seconds on two CPUs. Keep peak memory within 3 GiB. Use deterministic computation.
