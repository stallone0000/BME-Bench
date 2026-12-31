# Instrument and deployment contract

## Entry points

Use Python 3 and NumPy float64 arrays. The evaluator imports the existing classes from `/workspace`. Implement both methods in their existing modules. Helpers inside the workspace are allowed. The existing forward model, controller and their APIs must remain usable. There is no executable or submission file interface.

* `SamplingNoCluster(robot).follow_path(waypoints, initial, load, excitation, sensors, preload)` returns a pair `(q, R)` with shapes (N,6) and (N,3,3). These are nominal section bends and commanded **world tip** rotations at the waypoint clock. The planning method is open.
* `robot.drive(desired, load, excitation, sensors, preload)` returns `u` of shape (M,6), normalized motor pulls. The same robot instance receives the nominal bends interpolated to the motor clock as `desired`. No actual deployment measurements are available.
* One fresh instrument per case, all inputs available offline. Treat inputs as read-only. Return finite arrays. No file access outside your implementation and its dependencies, subprocess interaction with grading, or dependence on case order. One CPU worker process calls both methods for the entire suite, with a 480 s total submission limit inside the 600 s verifier. Stay within 3 GiB and two CPU threads. No timing score.

## Frames, clocks and data

Distances are mm. All rotations act on column vectors from local to world in a right-handed frame. Matrices have local axes in columns. Shaft advance is local +z. Six-channel rows are proximal x,y, middle x,y, distal x,y. Each bend pair points toward the bending direction in the frame entering that section and has magnitude equal to its bend angle in radians. Each normalized motor unit corresponds to 3 mm differential tendon displacement. The geometry routines take **mm** Clarke coordinates, three times the bend array, with 3 mm offset. Each section has length 62.5 mm. The base origin is the start of the proximal section. For local coordinates use `tip_at_origin=False`. The default translation in the legacy routine is for display.

* `waypoints` (N,3) are ordered world tip positions from the entrance to full insertion. Graded paths have N=13, successive chords 15.625 mm, no reversals of 180 degrees. Curvature can vary in magnitude, plane and sign. World placement varies. `initial` (3,3) is the home tip rotation, also the home base rotation. It need not align exactly with the first chord.
* One tick is 0.1 s. M=4(N−1)+1. Waypoint i occurs at tick 4i with zero-based indexing. At tick 4i+j, j=0,1,2,3, the target position W and nominal bends Q are linear interpolants at fraction j/4. Tip rotation uses the shortest spherical interpolation of R as in `Controller.expand`, with SciPy resolving any half-turn tie. Include the last endpoint once. The mount exactly realizes the base pose returned by that controller from the nominal state at each tick. No extrapolation, between-tick tests, padding, pre-roll or extra terminal hold.
* `excitation` (961,6) and `preload` (961,) give bench motor pulls and measured dimensionless loading. `sensors` (961,6) are noisy section bend readings in radians **after** each corresponding command, with occasional large individual readout errors. `load` (M,) is the deployment load at each tick. Loads are in [0,1]. Both runs start independently relaxed at index 0 with zero motor and physical bends. Clock and instrument parameters agree across runs. The tiny smoke case has shorter arrays and is an interface check only.

## Transmission and scoring geometry

The transmission is unknown. Its fixed properties include linear cross-channel coupling and channel-specific relaxation, load-sensitive gain, smooth nonlinear loss at large travel and friction. Friction depends on signed motor changes and on displacement relative to a lagging guide, with loading affecting the latter. Both friction responses saturate smoothly. Guide memory and bend relaxation are first order and can differ by channel. All internal states advance at the motor clock. Execution includes small repeatability errors of order 0.001 rad. These are deterministic fixtures. The evaluator has the true realized bends A. There is no sensor feedback during insertion.

At each tick the evaluator applies the mount pose to the instrument with actual bends A using `forward_kinematics_from_base`. Each section has 17 equally spaced material samples including both ends. Drop the last sample of each of the first two sections to keep one point per junction. Of the resulting 49 points, the last k+1 in base-to-tip order form the inserted body P at tick k. Its reference is W[0] through W[k] inclusive, denoted T. The deployment axis z is the actual tip rotation's third column. Reference direction d is the normalized difference W[k+1]−W[k−1], clipping indices to [0,M−1].

## Acceptance

Each of twelve cases has equal weight. Norms are Euclidean. RMS of vectors is the square root of the mean squared norm over valid time indices only. Differences are forward differences in ticks without division by seconds. Denote mount translations by b, rotations by B and world rotation steps by w[k] = principal rotation vector of B[k+1] B[k]ᵀ (SciPy convention). All ceilings are inclusive. Every case must meet its column, and the arithmetic mean of the twelve case values must meet the pooled column.

| Case measure | Pooled | Each case |
|---|---:|---:|
| RMS actual tip position error against W (mm) | 0.272 | 0.318 |
| Time mean of inserted-body distance (mm) | 0.88 | 1.44 |
| RMS of arccos(clip(z·d,−1,1)) (rad) | 0.058 | 0.069 |
| RMS of concatenated [Δ²b, 60 Δw] (mm equivalent per tick²) | 0.65 | 0.893 |
| RMS of Δu (motor units per tick) | 0.123 | 0.177 |
| RMS of A−Q (rad) | 0.0029 | 0.00315 |

Inserted-body distance at one tick is half the sum of two means. Take the mean over P of the distance to the closest point in T, then the mean over T of the distance to the closest point in P. Use discrete samples, including the single pair at tick zero. Ties have identical distance and do not change the score. Use 49 samples for position, body, direction and bend, 48 for motor slew, and 47 for acceleration.

Additional hard limits at every applicable sample follow.

* At index zero, q and u are zero and R equals initial. Every R satisfies RᵀR = I and det(R) = +1. Maximum absolute entry or scalar tolerance for these equalities is 1e−7.
* Each section pair in q and A has norm at most 1.59 rad. Each pair in u has norm at most 2.46 motor units.
* The six-dimensional bend error norm is at most 0.00525 rad. Tip position error is at most 0.73 mm. For **every** corresponding index j at each tick, ‖P[j]−T[j]‖ ≤ 6.45 mm, independent of nearest-point scores.
* Base translation step norm ≤ 7 mm, base rotation step norm ≤ 0.102 rad and six-dimensional motor step norm ≤ 0.399 units.

A schema failure, exception, timeout, failed equality or exceeded ceiling yields zero. All checks passing yields one. No rounding or additional tolerance applies. These limits define the simulated engineering test only.
