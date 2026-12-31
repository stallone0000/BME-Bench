from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s[:s.index('Each call')] + '''Each call contains seven synchronized RGB-D pairs, indices 0 through 6 in acquisition order. This is an offline window. Color and depth at a pixel share one exposure time and camera ray. Frame 0 is a stationary reference. Later frames use a top-to-bottom rolling shutter with negligible exposure duration per row. There are no dropped frames. Each burst observes a different rigid, opaque tissue patch with smooth folds, small protrusions and vascular texture. The surface is single valued on anchor rays. The target map covers the noise-free view from camera 0, including where its sensor failed.

''' + s[s.index('Images have'):]
s=s.replace('positive focal lengths in pixels and principal point (cx,cy)', 'positive focal lengths in pixels (50 ≤ fx ≤ 60 and 0.98 ≤ fy/fx ≤ 1.02) and principal point (cx,cy) within 1.5 pixels of image center on each axis')
s=s[:s.index('World coordinates')] + '''World coordinates coincide with camera 0. Each homogeneous pose maps **world to camera** at the midpoint of readout using column vectors. For a world point X and row y, define

    s = 2 y / (H−1) − 1
    qᵢ(s) = s aᵢ + s² bᵢ
    Xc = Rᵢ X + tᵢ + qᵢ(s).

The physical center is −Rᵢᵀ(tᵢ + qᵢ(s)). Orientation is constant within a frame. The row displacement q is expressed in camera coordinates in mm. Neither a nor b is a world-space velocity. Row time is continuous, including the midpoint between the two central rows. The measured Z and lifted XYZ use the instantaneous camera coordinates. Frame 0 has R = I and t = a = b = 0. The other odometry poses are coarse **midpoint** estimates. Expect overlapping views, motion of several mm and degrees between the first and last frames, and odometry errors on the order of a millimeter and a degree. Readout motion can vary abruptly from frame to frame. Individual true components of a and b have magnitudes at most 1.0 and 0.53 mm respectively.

Frame 0 is the exact depth and radiometric calibration reference. It still has noise, missing depths, glints and outliers. The color target is diffuse linear RGB in the reference exposure on [0,1]. In later frames diffuse color is multiplied by positive per-channel gains and a shared spatial illumination field, then shifted by a scalar black level. The log spatial field is a quadratic in image coordinates with possible saturation at the ends of its range. The illumination pattern and white balance can switch abruptly. Color includes spatially localized additive reflections and sensor noise before clipping to [0,1]. Zero Z marks a missing depth with possibly usable color. Valid inlier stereo measurements have additive noise in inverse Z, including spatial correlation, and a time-varying additive inverse-depth error field of degree at most two in pixel coordinates. Gross errors can occur in clusters. There are no reliability masks, motion coefficients or calibration labels in the input. True depths lie strictly between 18 and 65 mm.

''' + s[s.index('## Submission'):]
s=s.replace('returns a tuple `(final_poses, depth, rgb)`.', 'returns a tuple `(final_poses, depth, rgb, scan)`. A three-item tuple omitting scan declares zero readout motion and receives the same scoring.').replace('Raw camera-space unit normals, defined below','Instantaneous camera samples used as a common grid for raw normals, defined below')
s=s.replace('and RGB (H,W,3).', 'and RGB (H,W,3). The scan array has shape (7,2,3), with scan[i,0] = aᵢ and scan[i,1] = bᵢ. Frame-zero scan coefficients must be zero within 1e−5 per entry. Each coefficient component must lie in [−2,2]. To keep the moving projection from overtaking the scan, require ‖aᵢ + 2s bᵢ‖₂ ≤ 4 mm per unit of s at both s = −1 and s = 1 in every frame. This bounds the speed throughout the readout.')
s=s.replace('Allow for a total of 3 GiB including the evaluator and a 540 s worker deadline within a 550 s inner timeout for the entire suite.', 'The sum of the peak worker RSS (maximum across workers) and peak grader RSS must be ≤3072 MiB. The entire suite, including fixture generation, scoring and a reverse-order repeat of four scored bursts in a second process, has a 540 s deadline within a 550 s timeout. The external verifier allowance is 600 s.')
s=s.replace('five errors','six errors').replace('Pose means exclude frame 0.', 'Pose and readout means exclude frame 0.').replace('* Position is','* Readout is the arithmetic mean of ‖qᵢ(s) − qᵢ*(s)‖₂ over all H integer rows in frames 1–6, weighting every row and frame equally.\n* Position is')
s=s.replace('The same hidden inspection pose', 'Inspection uses a stationary global shutter. The same hidden inspection pose')
p.write_text(s)
