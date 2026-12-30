# Moving-target arc contract

## Integration

The grader calls `trajectory.plan(case)` once per phantom in a fresh isolated Python 3 process with current directory and import path including `/workspace`. Use Python 3.12, NumPy and the installed offline tools as needed. Edit only the part of `trajectory.py` starting at `# Extension point`, keeping that marker and all preceding bytes intact. The grader checks the prefix and uses its own instance of that code. You may create other files in the workspace. Supply any needed native binaries or build them within the time budget. A separate executable alone is never invoked.

Return a dictionary with exactly three keys, each mapping to a list of native Python integers. Boolean values are invalid. The default `json.dumps` representation must fit in 32,768 bytes. Only the return value is read.

| Key | Length | Meaning |
|---|---|---|
| `choice` | S | Zero-based local window index in each sector |
| `trim` | N | Signed range adjustment in integer mm, inclusive −4 through +4 |
| `speed` | N | Index in the supplied discrete velocity grid |

S is the number of mandatory sectors. N is the sum of the lengths of their selected windows. Concatenate the layers in sector order, within each window in ascending angle index. All indexing starts at zero. The same selection, ranges and speeds apply to all scenarios.

## Input dictionary

Arrays are NumPy arrays. Integer data use int64 and real arrays use float64. The phantom contains A ordered angle samples and M corresponding material points tracked through all phases. The benchmark domain has 2–12 sectors, 1–40 alternative windows per sector, 16–216 angles and 4–192 points. Every material point has equal weight.

| Field | Meaning |
|---|---|
| `windows` | List of S lists. Each item is a pair `(start, ranges)` with an integer start angle index and a strictly decreasing 1-D integer array of 7–11 nominal water-equivalent ranges in mm. Layer j uses angle index start+j. |
| `pitch` | Positive degrees per angle index along the prescribed rotation. The unwrapped angular coordinate is zero at index zero. |
| `spots`, `mu` | Positive integer vectors of length A giving spot count and total monitor units per layer at that angle. These workloads are fixed across trims. |
| `machine` | Dictionary with positive `v_max` in degrees/s, positive `a_max` and negative `a_min = -a_max` in degrees/s², and symmetric jerk magnitude `j_max` in degrees/s³. |
| `window`, `levels` | Maximum angular width of a single exposure in degrees, strictly between 0 and pitch, and number of uniform speed samples including both endpoints (16). |
| `up`, `down` | Positive minimum switching times in seconds for increasing and decreasing range respectively. |
| `wet` | Shape (3,8,A,M). Water-equivalent path length to each target point in mm for each uncertainty scenario, phase and angle. The three scenarios already include the specified range and setup effects. |
| `obstruction` | Shape (8,A,M). Fractional penalty in [0,1] from traversed sensitive tissue, shared across scenarios. |
| `period`, `phase0` | Positive respiratory period in seconds and initial phase in cycles in [0,1). |
| `band` | Positive width of the geometric coverage band in mm. |
| `goal`, `floor` | Desired effective coverage count and minimum acceptable count at every point in every scenario. |
| `limits` | Four positive case-specific ceilings in the score order below. These numbers are part of the input. |

Windows of successive sectors are separated and ordered, for every choice. The delivered range is the nominal range plus the corresponding trim. All ranges must stay positive and strictly decrease inside each window. The range correction circuit has a slew limit. Within each sector, adjacent trims may differ by at most 1 mm in absolute value. This limit resets between sectors. The first range of the next sector must be strictly larger than the last of its predecessor. Catalogue endpoints allow this reset for any permitted trims. No layers may be skipped, repeated or inserted.

## Mechanical validity and clock

The first and last speed indices must be zero. All indices lie in [0, levels−1]. Index k denotes element k of the module's `linspace(0, machine['v_max'], levels)`, in degrees/s. Exposure is at constant velocity, centered on the indexed angle. Exposure duration at index a is

`I = 0.005 * mu[a] + 0.002 * (spots[a] - 1)` seconds.

For adjacent layers the center distance is the positive index difference times pitch. Use direct unwrapped distances, including gaps across sectors. The switch minimum is down inside a sector and up across sectors. No switch precedes the first exposure or follows the last.

The supplied `calc_time_between_segments(irr_times, switch_times, angle_distances, max_window, idx, v0, v1, parameters)` defines the exact transition clock. Arguments are the N exposure durations, N−1 switch minima, N−1 center distances, window, destination layer index (1 to N−1), physical source and destination speeds, and machine dictionary. The value includes the full source exposure and the following transfer with zero boundary accelerations. It excludes the destination exposure. A nonfinite value, an exposure wider than window, or a transfer shorter than the switch minimum by more than 1e−7 s invalidates the submission.

The first exposure starts at time 0. Successive starts differ by the corresponding transition clock, without extra waiting. Total time T includes the full final exposure and no return sweep. T must agree within 1e−6 s absolute with the time returned by `fastest(irr_times, switch_times, angle_distances, window, machine, levels)` for the selected geometry. Any such feasible path is accepted. The second return value of that function is in physical speed units. Scoring uses the submitted path.

## Replay and grading

For each exposure starting at t, its phase bin is `floor(8 * ((t + I/2) / period + phase0)) mod 8`. Use binary64 arithmetic, no rounding of times. For each scenario and point read depth w and obstruction q at this phase and angle. A hit requires both strict inequalities `range - band < w < range`. Sum the following per scenario and point over the full plan.

* Effective coverage C adds 1−q per hit.
* Crossing burden B adds q² per hit, including fully obstructed hits.

Misses add zero. The minimum of C across all scenarios and points must be at least floor. Coverage and burden are geometric surrogates and have no absorbed-dose units.

The four losses below use arithmetic means over all 3M scenario-point pairs. Lower is better on every axis.

1. Cold loss is the mean of `max(0, goal - 1 - C)²`.
2. Hot loss is the mean of `max(0, C - goal - 1)²`.
3. Sensitive tissue burden is the mean of B.
4. Excess delivery seconds equal `T - ((S-1)*up + S*(7*Imin + 6*down))`, where Imin is the smallest exposure duration over **all A** angle samples. The subtracted term is a common electronics lower bound for the case.

Divide each loss by its corresponding entry in limits. Each ratio in every case must be at most 1. For each axis the arithmetic mean of its ratios over the 12 cases must be at most 0.94. Both checks are inclusive and have no extra tolerance. All schema, integration, motion and coverage constraints must hold in every case. A complete pass earns 1.0, otherwise 0.0.

## Resource and time limits

Use deterministic offline computation with two CPU cores and a working memory budget of 3 GiB. Harbor allows 600 s of wall time for the entire verifier, including shell setup and cleanup. Two earlier deadlines apply.

* **575 s shared across all 12 cases.** This clock starts when the Python grader enters its main function after imports. It includes prefix checks, process launches, phantom generation, workspace imports, any compilation, planning, output handling and all intervening replay. The grader checks elapsed time before launching each process and while it observes that process running (roughly every 50 ms). At 575 s or later, a launch check rejects the case and a running-process check terminates the process and fails the case. The clock never resets. A process already observed to have exited can still have its output replayed after this deadline.
* **585 s for the Python grader.** The shell starts this timer when launching Python, before imports. It includes all 12 cases, final replay, aggregation and writing results. If the grader is still running at 585 s, the shell terminates it and awards 0.0. A further 3 s before forced termination is for cleanup only.

The smoke runs only one tiny interface check. It gives no assurance about the grading limits.
