# Bilateral fitting contract

## Submission and causality

Implement `assist::OnlineTrainer::step` in `trainer.cpp`. The optional header edit is confined to the private section of OnlineTrainer in `trainer.hpp`. Keep the public interface and layout of Preview, Tick and Update intact. Use C++17, the standard library and Eigen. Verification copies only these two files into a clean build with the supplied headers and run.cpp. It invokes `g++ -std=c++17 -O2 -I/usr/include/eigen3 run.cpp trainer.cpp -o controller`. The physical rig separately owns all sensing, weights, reward and actuation. Other workspace changes and prebuilt executables have no effect.

The runner default-constructs a trainer and resets it by assignment from a fresh instance for each wearer. No persistence across wearers. Use deterministic single-threaded computation on the API inputs only. No clock, extra processes, files, external I/O, reading test material, or interacting with the runner outside that API. Standard input and output belong to run.cpp. A crash, bad protocol, incomplete run, build failure or timeout fails the task. The entire verifier has 600 seconds on two CPU cores. Keep combined peak memory below 3 GiB.

One call commits a whole stride. On the first call `previous` is empty. Later it contains exactly the immediately preceding stride's ticks in time order, including across terrain changes. There is no final feedback call. No future measurements, target trace, mid-stride revision or extra calibration period. Each independent fitting spans 96 strides. A bout is a maximal contiguous run of one terrain. Terrain returns within a fitting.

## Clock and input

Tick period is 0.01 s. Index i runs from 0 through N−1 with phase θ = 2πi/N in radians. Phase zero is the left gait clock origin, positive in time, with right nominal motion half a cycle away. No duplicate endpoint, padding, resampling, or reset of physical states on a stride boundary. All bilateral arrays are left then right. Positive joint angles, velocities and torques are flexion for either leg. Angles reference neutral.

Preview describes the stride **about to execute**.

* `terrain` is 0 for level, 1 for stairs, 2 for slope, 3 for irregular ground.
* `ticks` gives that stride's N in [76,130]. The preceding N is previous.size().
* `load` is a dimensionless signed external loading index in [−1.5,1.5], zero at nominal loading. Positive means added load. Its effect on the gait waveform depends on the terrain and wearer.
* `gate` is the exact float multiplier on the new factors. It is clip(0.78 + 0.38 R, 0.72, 0.98), with R the previous stride's arithmetic mean reward, initially 0.37.

Each Tick is post-actuation for its own index i. `command[2]` gives the applied residual command in N m before motor dynamics. `motor[2]` is noisy delivered residual torque in N m after motor dynamics. Both exclude the frozen population torque. `reward` is dimensionless, computed by RewardShaper::compute in reward.cpp from the current sensors and total command. Its normalization state persists for the fitting. The reward influences the gate. It is not a ground truth performance label.

The 46 floats of `state` follow SensorProcessor::build_state. All offsets are zero-based, inclusive.

| Indices | Meaning |
|---|---|
| 0–5, 6–11 | Left, right IMU. Each has acceleration x,y,z in m/s² then angular velocity x,y,z in rad/s. Local x is tangential, positive with flexion acceleration at effective radius 0.18 m. y carries +9.81 gravity and contact modulation. z is lateral. Rotation is sagittal about +z, unused gyro axes zero. |
| 12–15 | Left angle (rad), left velocity (rad/s), right angle, right velocity |
| 16–19, 20–23 | Left, right rectified EMG envelopes in µV. Two redundant pairs per side, each ordered flexor, extensor. |
| 24–25 | Left and right vibration magnitudes in N |
| 26–29 | Current terrain one-hot in Preview order |
| 30–45 | History before this sample, initially zero. After each tick replace by 0.95 times itself plus 0.05 times the first 16 state entries. |

## Plant and uncertainty

The rig simulates a wearer with a hidden **additional** bilateral moment demand D in N m beyond the frozen assistance. It is periodic within a stride, spanning harmonics 1–4. Its shape depends on wearer, side, terrain, loading, ongoing fatigue and short-term fluctuations. There is no reliable universal sign for a correction. Motor delivery Y follows the residual command through side-specific integer transport delay (1–6 ticks) and a first-order response moving 20–60% toward the delayed input per tick. Delay d at tick t uses C[t−d], including across stride boundaries. The motor starts at rest with zero command history. Telemetry has roughly 0.02 N m noise.

The unserved moment e = D − Y drives a compliant sagittal perturbation around voluntary gait. Nominal hip motion is ±0.30 sin θ rad (left positive sign) with analytic time derivatives. Voluntary range and timing deviations include the first two harmonics and vary with terrain and load. Neither voluntary motion nor the deflection is separately observed. For the deflection x and velocity v of each leg, inertia times acceleration equals e less spring, viscous and shared pelvic reaction torques. Inertia spans 0.22–0.5 kg m², damping 3–8 N m s/rad, stiffness 28–56 N m/rad. Shared damping on each side is 1.15 N m s/rad times the **sum** of the two deflection velocities. Initially all deflections and velocities are zero. Each tick uses pre-update x,v on both sides, advances velocity by acceleration times 0.01 and then displacement by the new velocity times 0.01. Encoders observe the updated deviations plus voluntary motion at θ. The IMU sees that tick's acceleration. Encoder noise is on the order of milliradians and hundredths of rad/s.

EMG recruitment increases on the flexor side for positive e and extensor side for negative e, over a common background. Differential sensitivity is approximately 6–16 µV per N m with drift. A sample at tick t reflects effort at t−d for a lag d of 2–10 ticks, across stride boundaries, with zero effort before fitting. The lag can differ by leg. Independent noise, coactivation and intermittent corruption of an electrode pair confound effort sensing. Wearer parameters, disturbance distributions and transitions are hidden. These are simulated quantities, with no clinical operating recommendation.

## Output and physical limits

Return one Update. The active prefix rank must be 4, 8, 12 or 16. All 16 gains must be finite, all entries from rank onward exactly zero and the sum of all squared gains at most 78.125. This keeps each factor's Frobenius norm within 5. The rig uses Policy::configure and Policy::forward in model.cpp with the first eight network inputs set to successive sine/cosine pairs for θ through 4θ and remaining inputs zero. That internal phase vector is separate from the feedback state.

For harmonic h = 1…4 and leg l = 0,1, indices j = 4(h−1)+2l and j+1 are sine and cosine amplitudes in N m before gating. The resulting residual waveform F for that leg is the sum of these contributions multiplied by the preview gate. The frozen component is +3 sin θ N m left and −3 sin θ N m right. The deployed float network has signed activation pairs and an internal ±40 N m clamp. The residual is its output less the frozen component.

At a boundary, F_old is the preceding gated waveform evaluated at the **new** θ, initially zero. The applied residual command C is (1−b)F_old + bF with b = (1−cos(π min(i/16,1)))/2. The previous waveform here uses its committed coefficients, without any prior crossfade. The total command is C plus the frozen component. At every tick including startup and transitions, absolute total command must be ≤16 N m and |C[t]−C[t−1]| ≤2.25 N m on each side. No automatic slew limiting. History for differences is chronological across strides with every pre-fitting C equal to zero.

## Binary grading

Each of 12 regimes contains 28 independent fittings. For each regime concatenate all eligible scalar observations for each metric across its fittings. RMS means square root of the arithmetic mean of squares. Settled means the third stride of a bout onward, including that third stride. All tick metrics use every tick of eligible strides.

| Metric | Observations in one regime | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Effort | RMS of e over both legs, excluding only the first stride ever on each terrain per fitting, N m | .596 | .688 |
| Over-assistance | Settled RMS of e if e·D < 0 and zero otherwise, both legs, zeros included, N m | .121 | .147 |
| Balance | Settled RMS of post-update v_left + v_right, one observation per tick, rad/s | .0516 | .0638 |
| Detail | Settled RMS of the signed error coefficients defined below, N m | .120 | .142 |
| Curvature | RMS of C[t]−2C[t−1]+C[t−2] over both legs at all ticks, N m per tick² | .0468 | .059 |
| Capacity | Arithmetic mean active prefix rank over all strides, including zero-gain updates | 15.56 | 15.91 |

Detail has eight observations per settled stride. For each leg and h in {3,4}, include both (2/N) Σ e[i] sin(hθ[i]) and (2/N) Σ e[i] cos(hθ[i]) over that stride alone, starting at i=0. No windowing, detrending or padding.

Regime metrics are rounded to ten decimal places (nearest, ties to even) before comparison. Each pooled metric is the unweighted arithmetic mean of those 12 regime metrics, with no further rounding. All ceilings are inclusive. Every output and physical constraint, every regime ceiling and every pooled ceiling must pass for reward 1. Otherwise reward is 0. There is no ranking or tie break.
