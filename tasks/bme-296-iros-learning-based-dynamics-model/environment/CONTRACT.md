# Commissioning a flexible instrument

This is a simulated bench test. Every row is a different assembly, with three serial bending sections and three antagonistic tendons per section. Calibration and deployment share that assembly's mechanics. Encoders report spool travel, not the effective tendon motion inside the instrument. Transmission depends on motion history and varying payload. Calibration covers excited motions under changing loads. Deployment includes new command sequences, changing speed, reversals and payload shifts. Section-to-section routing, stiffness, dissipation, inertia, nonlinear strain response and friction vary. Factory memory channels reflect common material behavior and cannot fully describe the transmission. There is no supplied law for the actual bend response.

## Submission

Complete the two editable tails after the literal `# EDIT BELOW` lines in `models/dynamics.py` and `models/policy.py`. Keep the prefixes byte-identical, including the newline before the marker. Leave the markers, classes, signatures and other workspace files intact. Helpers and imports can go in those tails. The harness checks protected source and runs `models.session.Session` afresh. Only the two hooks and their in-process state are used. Standalone programs, external assets and saved results have no role. Use installed Python libraries, deterministic CPU operations and the supplied inputs only. Do not inspect the harness, access files or processes for data, change the runtime or other modules, communicate over the network or write to stdout (reserved for tensors). Treat input tensors as read-only. Batched optimization may use shared tuning parameters, but never use ordering as an identifier.

Evaluation uses Python 3 with PyTorch default dtype float64 and seed 0. All tensors described below are finite CPU float64, including returns. Inputs need not be contiguous. Use at most two CPU threads. The full evaluation has a 570 s internal watchdog within a 600 s verifier budget. Keep total memory below 3 GiB including the harness. The single small all-rest smoke run uses shortened calibration and prediction lengths. It checks shapes and finiteness only.

## Clocks, frames and channels

One step is 0.020 s. Index t labels the instant before interval t. A command and payload at t are held until t+1. All sequences start at rest with zero travel, velocity, bend and memory, including the previous bend. There is no missing data, implicit interpolation, time shift or padding.

* Sections run from base to tip. Nine motor channels are three consecutive trios. Motor readings are signed pull distance l in mm from neutral and rate v in mm/s. Positive means shortening. Commands are requested rates in mm/s. Encoders are exact. Load w is a known scalar payload fraction in [0,1] corresponding to 0 through 100 g.
* Bend q is six coordinates in mm, two per section in local x,y order. Each pair is an effective differential shortening toward those axes at a routing radius of 18 mm. The three local cable directions are 0, 120 and 240 degrees from +x toward +y. `models.plant.routing()` gives the ideal 6 by 9 projection for row vectors. Measured q is an optical section estimate with independent zero-mean Gaussian noise of 0.0015 mm standard deviation per coordinate per noninitial sample. Repeated readings of a given sample in a trace share its noise.
* State has 30 entries in order l[9], v[9], q[t][6], q[t-1][6]. For predicted states the last two fields contain the model's bends, with measured history retained until replaced. The drive has 27 memory channels in three consecutive groups of nine, indexed by tendon. `Drive.advance(lv,u,h)` is the authoritative factory update, where lv is the concatenation of l and v. It gives the exact next lv and the next factory memory. Neither the drive nor the measurement process changes between stages.
* `models.plant.pose(q)` gives the noiseless tip geometry for arbitrary leading dimensions. Three untwisted 256 mm circular arcs bend toward the local pair direction through the pair norm divided by 18 radians, continuously straight at zero. The base frame is right-handed, neutral tip at (0,0,768) mm with identity orientation. Pose fields are xyz in base mm followed by the nine row-major entries of the active tip-to-base rotation. Matrix columns are tip axes in the base frame. Targets and scoring use true bends without measurement noise.

## Session order

The hidden suite has B=288 randomly ordered assemblies across 12 regimes, 24 per regime. The batch order remains fixed. Different traces of an assembly start from independent resets with the same mechanical parameters. A call involving flattened rows preserves batch-major, trace-minor order.

1. One `Transmission.fit(observations, commands, loads, memory)` call should configure that instance in place. For B assemblies, N runs and T transitions the shapes are [B,N,T+1,30], [B,N,T,9], [B,N,T,1], [B,N,T,27] respectively. N=10 and T=112 in grading. Index i of memory contains the factory memory **after** interval i. Observation i+1 is the measured result of that interval. A single `Planner(dynamics)` is then constructed with the calibrated Dynamics object.
2. Prediction uses twelve new runs per assembly. The factory state is warmed through 64 measured transitions. The harness starts with state at instant 64 and calls `Dynamics.recur_forward` for intervals 64 through 111, feeding back each resulting state and memory. No gradient recording during this test. `Transmission.forward(obs, lv, new_h, load)` receives [12B,30] current state, [12B,18] next encoders, [12B,27] next memory and [12B,1] current payload. Return [12B,6] bend **increments** over that interval. No access to later commands or measurements. The model must also support B rows for planner use. Keep this transition free of side effects. `Dynamics.forward(input,h)` takes the concatenation of state, command and payload, and the separate current memory. It returns next state and next memory. It does not update the stored prediction history.
3. Control begins from a new reset. The prediction runs are unrelated and the model's stored prediction memory is stale. `Planner.forward(obs,h,last,ref,loads)` runs at instants 0, 30, 60 and 90. Its first three tensors are [B,30] current measured state, [B,27] current factory memory and [B,9] previous executed command (zero before interval 0). Reference [B,45,12] lists poses at t+1 through t+45. Loads [B,45,1] cover intervals t through t+44. All 45 are real, including the final 15 preview points past the scored path. Only this packet's first 30 intervals execute. No intermediate feedback is available. You may retain controller state between calls.
4. Return [B,30,9] raw command **differences** in mm/s. The wrapper adds their cumulative sum to the last executed command. Each resulting nine-vector separately has its trio means removed, then all nine components are scaled by min(1,10/(max absolute centered component + 0.00001)). This does not reset the cumulative sum inside a packet. The next call's last command and factory state reflect the actual constrained sequence. The physical plant always executes the constrained commands independently of the submitted model.

## Scoring

The score is binary. All below are inclusive comparisons on unrounded float64 values. There is no nearest-frame matching, axis alignment, offset removal, frame exclusion, discount, tie-break or reset at packet boundaries.

For each pose pair let P be the Euclidean distance between positions in mm. Let A be the rotation angle in degrees, computed as (360/π) asin(min(1, ||R1 − R2||_F / √8)), using the Frobenius norm of the rotation difference. RMS is the square root of the arithmetic mean of squared values, with equal weight per sample.

| Quantity | Pooled maximum | Maximum RMS in each regime |
|---|---:|---:|
| Prediction P (mm) | 0.58 | 0.735 |
| Prediction A (degrees) | 0.076 | 0.097 |
| Tracking P (mm) | 1.74 | 2.14 |
| Tracking A (degrees) | 0.326 | 0.41 |
| Command change (mm/s) | 0.342 | 0.415 |

Prediction compares poses of predicted and true bends at instants 65 through 112 of all twelve withheld runs. Tracking compares executed poses with their targets at instants 1 through 120. Command change samples are the nine individual signed component differences u[t] − u[t−1] for t=0 through 119 with u[−1]=0. The table applies once over every relevant sample pooled together and independently to every regime's samples. Regimes group similar physical conditions, and their labels are unavailable to the model.

In addition, every predicted bend component must have absolute value at most 20 mm. In control, each executed rate must have magnitude at most 10 mm/s plus 1e-8 mm/s numerical tolerance, and each trio sum must have magnitude at most 1e-8 mm/s. At every scored control step, require simultaneously

* absolute travel of every motor at most 3.75 mm,
* instantaneous tool clearance error bound P + 200 sin(π A / 360) at most 11 mm (P in mm and A in degrees). This bounds the displacement of any point within 100 mm of the tip fixed to its frame,
* absolute command change per motor at most 3.95 mm/s, including entry from rest.

Out-of-contract edits, malformed outputs, execution failure, timeout, nonfinite scored values or any failed bound yield zero. Meeting every requirement yields one.
