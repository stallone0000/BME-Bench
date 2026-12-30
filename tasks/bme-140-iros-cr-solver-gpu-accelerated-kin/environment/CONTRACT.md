# Moving access phantom

Plan one offline instrument scan per call. The supplied reference is a desired measurement path. Exact tracking may be infeasible. All calibration histories and obstacle motions are known before planning. The command history is shared across the three possible responses. There is no feedback during the scan.

## Integration

In the existing package, edit both `arm/tdcr_robot.py` and `arm/traj_optimizer.py`. Keep the class names and callable interfaces. Preserve the tendon length and forward geometry APIs. The fixed files `arm/cc_robot.py` and `arm/__init__.py` must remain byte-identical. You may add regular Python files under `arm/`. Only the Python package source is staged. The grader uses Python 3 in isolated mode with the package parent on the import path, CPU libraries in this image, single-threaded BLAS, no external files or network. Use deterministic, in-memory computation with no dependence on previous calls. The package is read-only during grading. All eighteen plans share a 510 s worker limit and 2500 MiB address space. Execution time within the budget is unscored.

* `TrajOptimizer(case).optimize_tip_traj_follow()` returns a NumPy float64 array U of shape (N,4,2) of commanded bend vectors. U[0] and U[N−1] must match start and goal respectively within 1e−9 absolute per component.
* `TDCRRobot.respond(U,case)` returns the realized vectors Q as a NumPy float64 array (3,N,4,2). Support any finite commands within the mechanical bend bound, including straight sections. The grader checks both your plan and a componentwise linear ramp from start to goal inclusive at equal time intervals.
* The grader uses these methods, `TDCRRobot.calculate_tendon_lengths(U)` and `TDCRRobot.forward_kinematics(Q)`. It independently checks response, cable lengths, all disk positions and tip rotations within 1e−8 absolute per component. It independently scores U. All returned values must be finite. A separate executable or precomputed output is ignored.

## Inputs and frames

Each case is a dictionary of read-only NumPy float64 arrays. N is the number of knots including both endpoints, M is the number of spherical exclusions. The hidden suite uses N = 33, 6 ≤ M ≤ 10. The time step is exactly 0.1 s, knot k occurs at 0.1 k s, and indices start at zero. All distances are in mm. Angles are in radians except the orientation score and its limits, which use degrees.

| Key | Shape | Meaning |
|---|---|---|
| start, goal | (4,2) each | Fixed endpoint commands |
| position | (N,3) | Desired tip origin in base coordinates |
| rotation | (N,3,3) | Desired tip frame, local to base |
| lag | (3,N,4) | Fraction of preceding command retained, in [0,0.5] |
| gain | (3,N,4,2,2) | Dimensionless section response matrices |
| bias | (3,N,4,2) | Additive bend offsets in local coordinates |
| centers | (N,M,3) | Exclusion centers in the base frame, persistent column identities |
| radii | (M,) | Positive constant exclusion radii |

The base origin is fixed at (0,0,0) with identity orientation. Coordinates are right-handed with column vectors and active rotations. Four inextensible 35 mm sections run from base to tip in increasing index order. In each section's incoming frame the two bend components are the total bend angle times the unit xy direction of bending. An unbent section extends along local +z. Bending follows a planar circular arc with uniform turning per arc length and no added axial twist. The outgoing frame is the incoming frame for the next section. Zero bend has no preferred azimuth. The fixed kernel defines the frame and sampling conventions exactly. Its output shape for Q is (3,N,37,4,4), homogeneous local-to-base poses. The tip is disk 36 with no distal extension. Disk 0 is the base. Each section contributes nine equally spaced further disks including its end, without duplicating junctions.

For each scenario, time and section the drive input is the convex mixture of the current and immediately preceding commanded vectors with weights 1−lag and lag respectively. Use U[0] as the predecessor at time zero. The output is gain times this input as a column, plus bias, using all coefficients at the current index. There is no recurrence on realized bends, clipping or interpolation of calibration arrays. All three scenarios count equally.

## Mechanical acceptance

* Commanded and realized section bend norms must each be ≤ 1.78 rad at every knot.
* The motor lengths are the (N,4,3) output of the supplied tendon map on **commands**. Each termination section has three tendons at radius 2.4 mm and azimuths 0, 2π/3, 4π/3 measured from local +x toward +y. Each runs through all sections up to and including its termination, at the same local azimuth. Lengths include the straight offsets. Motor speed, acceleration and jerk arrays V, A, J are successive first differences along time, each divided by 0.1 s. A difference is later minus earlier. Thus V starts at k=1, A at 2, J at 3. No initial rest, repeated endpoints, periodic wrapping or padding enters these differences. Every absolute speed must be ≤ 3.83 mm/s and every absolute acceleration ≤ 13.95 mm/s².
* The modeled body is the union of closed radius 3.5 mm balls at the 37 **realized** disk centers. For each adjacent time interval all centers, including obstacle centers, move linearly between their endpoint positions at the same fractional time. Require surface separation ≥ 0.54 mm for every disk vs every exclusion and ≥ 3.80 mm for every pair of disks with index difference ≥ 3, at every simultaneous time including endpoints, in each scenario. Separation is center distance minus both radii. Coincident relative endpoints give a constant distance. There is no extra spatial interpolation between disks. Exclusions may overlap each other. Their arrangement is unrestricted. Scans can involve distributed obstacles or narrow moving apertures. Neither the starting shape nor the endpoint ramp bounds the intermediate excursion.
* Every individual tip position error must be ≤ 1.96 mm and every individual orientation error ≤ 1.59°. Tip errors are assessed at knots only. There is no time shift, re-alignment or matching across knots.

## Scoring

Position error P is the Euclidean distance of realized and desired tip origins. Orientation error R is the unsigned principal rotation angle in degrees of desired transpose times realized rotation, in [0,180]. Both arrays have one entry per scenario and knot. For an array X, its order-p mean is (sum of |X|^p over all entries divided by the number of entries) raised to 1/p. All times including both endpoints enter the pose scores. Motor arrays count each scalar entry once, with no scenario duplication.

| Array | Order | Pooled maximum | Maximum for each scan |
|---|---:|---:|---:|
| P (mm) | 4 | 0.795 | 1.12 |
| R (degrees) | 4 | 0.67 | 0.88 |
| V (mm/s) | 2 | 1.13 | 1.42 |
| A (mm/s²) | 2 | 2.95 | 4.84 |
| J (mm/s³) | 2 | 12.85 | 25.3 |

The pooled score uses all scalar entries across all scans before taking the mean and root. Every mechanical requirement, every scan maximum and every pooled maximum must pass for reward 1.0. Otherwise the reward is 0.0. Comparisons are inclusive using unrounded float64 values, with no extra tolerance beyond the explicit interface checks. Ties are equivalent and no ranking is used. No particular planning method is required.
