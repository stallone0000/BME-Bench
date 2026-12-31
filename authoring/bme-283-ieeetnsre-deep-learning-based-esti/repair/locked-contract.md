# Field recorder contract

## Submission

Edit only the final function region of each of `frames.py` and `gait.py`. Keep all bytes before each final `def` and the two entry point names and signatures. Both regions must change. Helpers and imports can follow the entry point or be nested. The grader checks the prefixes, fixed instrument files and weights, then runs only those modules and the two edits in a fresh directory. Use the installed CPU Python stack. Do not alter instrument state, other modules, model parameters, input arrays or the evaluation process. No external files, network, subprocesses, access to test machinery, inter-record adaptation or persistent state. Do not write to stdout. Functions must be deterministic, with no dependence on evaluation order. Compute using the given walk and its calibration only. The worker has two CPUs, a 530 s limit for all walks combined and a 3 GiB working budget. The verifier has 600 s overall.

## Coordinates and time

All inputs to the functions are float64 NumPy arrays. Accuracy trials use N = 2048 field rows at nominal 100 Hz. Interface and physical checks also include N = 128 at the same rate, with full calibration. Calibration length M = 1536. Time is in ticks of 0.01 seconds from lower-back sample zero. Use zero-based indices throughout. Full walks are available offline, including future samples. No transition between records is observed or scored.

- Site order is lower back, left dorsal foot, right dorsal foot. Each six-vector has three free accelerations (m/s²) followed by three angular velocities (rad/s) in a common right-handed frame, forward, left, up. Angular velocities use the right-hand rule. The fixed front end rotates both sensor vectors with the unit sensor-to-world quaternion (scalar first, antipodal signs equivalent) at their own acquisition times and subtracts 9.80665 m/s² from vertical specific force. No gravity remains.
- Force columns always mean left then right. Forces are upward vertical ground reactions divided by body weight (BW), so a combined load of 1 is one BW.
- Each participant supplies a separate synchronized calibration walk `lab[M,3,6]` and its plate measurements `forces[M,2]`. Same conventions, same participant-specific mechanics, complete data, independent walking conditions. Row zero of this walk has no temporal relationship to the field recording. The field labels are unavailable.
- Simulated walking has alternating footfalls and continuous overall support. Pace, left/right asymmetry, swing excursion, double support and weight acceptance vary. Pelvic motion is an imperfect proxy for whole-body motion. Lateral weight shift, pitch, roll, yaw and foot impact carry information about transfer. Participant-specific gain, cross-axis coupling, delay, sway and soft tissue dynamics affect these signals. Field recordings can contain elastic mount vibration, impulsive sensor errors, short packet gaps and slow changes of cadence. These are engineering phantoms and the limits below are benchmark requirements only.

## Physical envelope

These ranges describe the population and recorder. They do not imply a fixed waveform, a particular gait phase at time zero or independence between disturbances. Calibration and field draws share sensor gains, axis mixing, segment response and the participant’s affected side when one is present. They can differ in speed, loading shape, support times and swing amplitude. A field walk can combine several disturbances.

- Nominal stride frequency is 0.75–1.18 Hz with smooth instantaneous variation up to about 20% either way. Stance spans 59–72% of a stride per foot. Relative phase can deviate from half a cycle by up to 0.23 radians. Limb loading and duty can differ even at the same cadence. Swing excursion scale is about 0.75–1.25 times nominal, in addition to speed effects. A stride averages about one BW of combined load. Scored truth stays in [0.55, 1.55] BW combined and is nonnegative per foot.
- The back acceleration includes contributions from both moving lower limbs. The relation to whole-body acceleration can change with gait. Each site has axis gains in [0.72, 1.32], small rotations (typical angular SD 0.05–0.10 rad per axis), additional cross-axis mixing of a few percent and effective registration offsets of −0.8 to +2.2 ticks in addition to soft-tissue response. Mechanical resonances span roughly 7–35 Hz with damping ratios around 0.4–0.9. These effects remain in the world-frame observations.
- For scale, typical per-axis excursions in forward, left, up order are about (0.6, 0.6, 1.1) m/s² and (0.14, 0.11, 0.3) rad/s on the back, (12, 0.65, 4.8) m/s² and (0.23, 1.55, 0.3) rad/s on a foot. These are reference scales, not clipping bounds. Additive background noise has SD around 1–2% of these scales. Field vibration can reach about 42% of scale in the 9–24 Hz band. Brief one-to-three-row excursions can add up to nine times scale, with up to 52 such events per walk. Up to seven loss bursts per site can each remove up to 25 rows, with possible overlap and additional gaps of up to 12 rows at either endpoint.
- True device times T satisfy |T[i,j] − i| ≤ 18 ticks and adjacent increments in [0.85, 1.15]. Drift includes curvature and smooth variation over seconds. On full records the first beacon is within the first 35 slots, successive spacings are 18–55 rows and the final beacon is within 60 rows of the end. Independent jitter has SD around 0.3–0.6 ticks. Up to three superposed signed bias episodes per foot can last 1–5 seconds each. Each can contribute roughly 2–15 ticks, varying in magnitude within a run. The true clock bounds do not apply to corrupted observations.

## Clock interface

`frames.synchronize(x, stamps, lab, forces) -> times`

- `x[N,3,6]` contains the field measurements above. The back uses the master clock. Row i at a foot means device sample i. Within a device all axes and quaternion are synchronous. Packet gaps are marked by six NaNs on a site. Each channel has valid samples. Lost slots still have times.
- `stamps[N,2]` holds sparse estimates of master acquisition time for the two foot samples on each row. NaN means unavailable, independently of measurement validity. These are absolute fractional ticks, not offsets. There are multiple beacons per foot. Smooth time warp is possible within a walk. Beacon errors include jitter and correlated runs of large errors with either sign. First and last acquisition times need not coincide with the back endpoints.
- Return a finite floating NumPy array `times[N,2]` giving the estimated master tick of each local foot sample, including missing samples. For every entry require |times[i,j] − i| ≤ 25. Every adjacent increment down a column must be in [0.75, 1.25]. Negative times and times past N−1 are legal. No rounding.

The instrument interpolates each field channel to master ticks 0 through N−1 on the times supplied (identity for back). It ignores nonfinite samples, linearly interpolates between the two bracketing valid samples, uses the exact value at a valid knot and holds the nearest endpoint outside the valid range.

## Force interface

`gait.reconstruct(aligned, prior, lab, forces, lab_prior) -> correction`

- `aligned[N,3,6]` is the resulting synchronized recording. The frozen instrument supplies raw estimates `prior[N,2]` and `lab_prior[M,2]` for this recording and the calibration walk respectively. Each site occupies six consecutive channels. Input normalization uses fixed source statistics. The supplied pipeline casts normalized windows to float32, runs the network in evaluation mode, accumulates in window order, divides overlap sums by counts in float32 and returns float64 priors.
- The instrument uses complete 64-tick windows starting at 0, 48, 96, … while the exclusive end is at most the record length. It appends a final flush-right window if its start is not already present. No external padding. Internal convolutions have one zero on each side. Recurrent state resets at each window. Estimates at a given tick receive equal weight across all covering windows. There is no time shift or trimming. Values may be negative.
- Return a finite floating NumPy array `correction[N,2]` in BW. The final estimate P is prior + correction in float64, without clipping, thresholding or smoothing by the grader. On **every frame**, both forces must be ≥ −1e−7 BW and their sum must lie in [0.45, 1.65] BW. All output arrays are converted to float64 before use. Inputs must be preserved byte for byte. For both returned time maps and final forces, the maximum absolute difference permitted under arbitrary quaternion sign flips is 1e−10, and under repeat evaluation after intervening walks it is 1e−12.

## Grading

Each trial is scored separately. Let Y be field plate truth, T true foot acquisition times, E = P − Y, and S(A) the row sum across feet. All means use equal weights over all indicated scalar entries. There is no rounding or best-shift alignment. The transfer set includes precisely rows where the smaller of the two true forces is at least 0.04 BW and is always nonempty.

| Error | Trial value | Pooled limit | Every regime |
|---|---|---:|---:|
| Clock (ticks) | mean absolute error of times vs T over both feet and all N samples | 0.16 | 0.32 |
| Bilateral (%BW) | 100 × mean absolute E over N × 2 entries | 1.34 | 1.72 |
| Total (%BW) | 100 × root mean square of S(E) over N rows | 1.61 | 2.42 |
| Transfer (percentage points) | 100 × root mean square of P_left/S(P) − Y_left/S(Y) on the transfer set | 3.85 | 5.05 |
| Loading rate (BW/s) | 100 × mean absolute value of E[i+1,j] − E[i,j] over both feet and i = 0,…,N−2 | 0.51 | 0.59 |

All samples count, including interpolated and extrapolated rows. No wrapping at endpoints. Each regime averages independent trial values per column. Ten regimes use 20 walks each. Two populations with prolonged timing disturbances each use 44, for 288 accuracy walks in total. Pooled values give each of the 12 regime means equal weight regardless of walk count. The every-regime test uses the maximum of those 12 means separately for each error. Ties have no effect. Every pooled value and every regime value must be **at or below** its corresponding limit, in addition to all interface and physical constraints. Reward is 1.0 only for full success and 0.0 otherwise.
