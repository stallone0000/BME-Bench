# Rehearsal contract

This is a simulated planning task. A synchronized rehearsal of the obstacle motion is available before both arms move. The obstacle paths are exogenous and repeat on execution. You may use the entire input for the current trial, including future frames. Do not use other trials, external data, verifier code or files outside the workspace as inputs. The same deterministic implementation must handle every trial. The physical limits below define this phantom only.

## Integration

The working directory is `/workspace`, on the Python import path. In each trial the driver calls

```python
from functions.env_closest_point import reconstruct
from functions.collision_optimizer import CollisionOptimizeSolver

centres = reconstruct(reference, clouds, anchor)
q = CollisionOptimizeSolver().solve(reference, centres)
```

Complete those two entry points in place. Additional local modules are allowed. The calls receive independent copies of the reference, with a fresh solver and a copy of the reported centres. Communicate scene estimates through that array alone. Arrays are NumPy float64. Return finite arrays of the exact shapes below. The grader runs its own copy of the plant, limits and cost. No command-line script or saved path file is consulted. Import and execution must succeed offline within the 600 s verifier budget for the whole suite on two CPU cores. Keep usage below 3 GiB. There is no speed score.

## Signals and clock

* A graded recording has N=81 knots with integer indices k=0 through 80. Time is k times 0.100 s, beginning at pickup. All inputs are aligned to those knots with zero lag, including both camera calibration and the two joint streams. The tiny smoke recording is shorter. Units are metres, seconds and radians unless annotated.
* `reference` is (N,14). The first seven entries in a row are arm 0 in joint order 1 through 7, the rest arm 1 in the same order. These are absolute nominal configurations. There is no angle wrapping or retiming. `q` has the same layout and gives the actual commanded configurations, with ideal execution.
* `clouds` is (N,2,3,15,3) in time, obstacle, camera, return slot and world xyz order. Each obstacle is a solid sphere of radius 0.030. The two segment labels are stable. Slot number carries no point correspondence across frames. An absent return is an all-NaN triplet. There is no padding with zero coordinates. Whole views and entire tracks can be missing for consecutive frames. The returns already exclude robot surfaces and are cropped to the union of 0.30 radius capsules about nominal link segments, including boundaries.
* The three cameras observe partial spherical surfaces. Directions from the scene towards the cameras are proportional to (1,0.1,0.9), (−0.45,1,0.85), (0.05,−1,0.7) in camera index order. The cameras report world coordinates with a time-varying additive translation per view shared by both tracks. `anchor` is (N,3,3), giving the measured world xyz of a stationary target at world zero for each camera and time. It carries the same translation as that view. Both streams include independent millimetre-scale scatter and outliers. Expect changing coverage, registration jumps, displaced reflections, and some inaccurate anchor readings. No clean flags or exact noise statistics are available. Physical motion is smooth through missing observations.
* Return `centres` of shape (N,2,3), containing the estimated true world xyz of each sphere centre in the original label order at every knot, including missing ones. Do not swap identities or report nearest surface points. Clearance uses hidden true centres.

## Robot and geometry

`functions/arm.py` and `functions/base.txt` specify the authoritative model. The world is the right-handed base frame of arm 0. The supplied homogeneous matrix maps local column points on arm 1 to world coordinates. Use it as stored. Positive rotations follow the right-hand rule. Starting at the base, each joint translates by its XYZ in the preceding frame, rotates about local x by ROLL times π/2 and rotates about the resulting local z by its joint angle. The joint axis passes through that translated origin.

`frames(q)` returns nodes (N,2,8,3), joint axes and joint origins (both N,2,7,3), in world xyz. Node order is base, joint origins 1, 3, 4, 5, 7, then two points at 0.107 and 0.2104 along the final local z from joint 7. The final point is the tool centre point (TCP). Every consecutive pair of nodes defines a closed line segment. The robot envelope is the union of these seven segments thickened by the corresponding `RADII` in order, including spherical end caps. This includes the instrument envelope. There is no separate payload geometry or orientation score.

At each inspection time define three signed surface gaps in metres.

* The arm-pair gap is the minimum over all 49 cross-arm segment pairs of Euclidean segment distance minus both radii.
* For each arm, its environment gap is the minimum over its seven segments and both obstacles of Euclidean centre-to-segment distance minus segment radius and sphere radius.

Minimize over closed segments including endpoints. Overlap gives a negative gap. Tied distances contribute a single minimum value. There are no within-arm, table or obstacle-to-obstacle constraints.

## Hard checks on every trial

1. Both endpoint rows of q must match the corresponding reference rows elementwise.
2. Every q row obeys the inclusive per-joint position limits of `BoundsCalculator(100)` on each arm. Absolute first differences are bounded componentwise by its `vel_limit`, absolute second differences by `acc_limit`. These arrays already include the time-step factors. No jerk bound applies. First differences use rows k+1 minus k for k=0 through N−2. Second differences use row k+1 minus twice row k plus row k−1 for k=1 through N−2. No circular, padded, or implied rest samples.
3. All three gaps must be at least **0.032 m** at each knot and at fractions 1/4, 1/2, 3/4 of each interval. Interpolate absolute joints and true sphere centres linearly in time, then evaluate geometry. These are discrete safety checks. No extra samples outside that set are graded.

Allow 1e−7 absolute error in each hard comparison in the stated units (rad, rad per step, rad per step squared, or m). Invalid outputs and exceptions fail the task.

## Performance

Each trial yields five losses. Use Euclidean vector norms without dividing by the number of coordinates. Means weight each specified item equally. All performance metrics use knots only.

1. **Centre error** in mm is 1000 times the mean norm of estimated minus true centre over N knots and two obstacles.
2. **TCP error** in mm is 1000 times the square root of the mean squared norm of actual minus nominal TCP over N knots and both arms.
3. **TCP acceleration** in m/s² is the square root of the mean squared norm of TCP second differences divided by 0.100² after taking the root. Average over both arms and all N−2 interior knots.
4. **Joint cost** in rad is the square root of the mean of `objective_function` over the N−1 intervals. For interval k use current state q[k], reference joint reference[k+1] and x=q[k+1]−q[k]. For each arm J has columns axis cross (current TCP minus joint origin) at q[k]. Use the Moore–Penrose pseudoinverse (NumPy pinv default, relative cutoff 1e−15) times nominal TCP at k+1 minus current TCP at k, with the subtraction inside the product. Limit each resulting seven-vector to norm 0.01 by radial scaling as in `set_target`. Concatenate to form u. The interval value is ‖u−x‖² + ‖x‖² + 5‖q[k+1]−reference[k+1]‖².
5. **Clearance deficit** in mm is 1000 times the square root of the mean of max(0, 0.100−gap)² over N knots and the three gap channels. The preferred buffer is distinct from the hard floor.

There are twelve hidden physical regimes with three independent recordings each. Average the three trial losses within each regime separately for each metric. The pooled value is the arithmetic mean of the twelve regime values. Compare unrounded numbers inclusively. Each column is compulsory.

| Loss | Pooled maximum | Maximum in each regime |
|---|---:|---:|
| Centre error | 1.215 | 1.47 |
| TCP error | 61.8 | 70.5 |
| TCP acceleration | 0.073 | 0.0855 |
| Joint cost | 0.450 | 0.518 |
| Clearance deficit | 33.5 | 38.5 |

Reward is 1.0 only if every limit and interface requirement passes, otherwise 0.0. The smoke check tests the interface alone.
