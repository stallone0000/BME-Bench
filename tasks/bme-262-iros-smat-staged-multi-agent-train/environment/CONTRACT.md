# Effort-proportional bilateral hip control

## Integration

The evaluation imports `Controller` from `/workspace/exo_policy.py`. Replace the starter subclass below the line `# Compensation extension`. Keep that line, the entire file prefix, `net.npy` and `hips.txt` byte-identical. Keep Controller a subclass of ExoPolicy. Helpers below the line and local Python modules in /workspace are allowed. Use the installed CPU Python stack. The working directory is /workspace. Runs are offline. No external state, test inspection, process interaction, modifications to the runtime, assessor or fixed actor, or information from other trials. Use deterministic calculations.

For each of 36 independent trials (six regimes, six trials each) the harness constructs `Controller()` with no arguments. It invokes two methods once each, in order, at each zero-based tick k from 0 through 1299. Time is 0.02 k seconds. A separate Python process hosts the controller with /workspace on its module path. It receives only the current call inputs. Each call must finish before the next observation becomes available. The same process may construct multiple fresh controllers. Do not identify trials by constants, replay recorded trajectories or use hard-coded answers. Use no subprocesses, external services or inter-instance state.

* `estimate(self, frame)` returns a length-4 real vector of current anatomical angles and angular velocities.
* A separate fresh ExoPolicy per trial consumes this estimate with `step(*state)`. The nominal output is its own unmodified normalized command. The nominal-deviation bound always uses this full output even at reduced effort.
* `drive(self, frame, state, nominal)` receives the same frame values, a copy of the estimate, and the nominal two-vector. Return a length-2 real vector of normalized motor requests. Treat inputs as read-only. Each return must convert to a finite float64 NumPy array with shape (4,) or (2,) respectively.

All paired quantities are right then left. All four-vectors are [right angle, left angle, right velocity, left velocity]. Zero is neutral sagittal hip angle. Flexion is positive for angle (rad), angular velocity (rad/s) and torque (Nm). There is no angular wrap. A positive torque times a positive velocity delivers positive work. Paired channels share a clock. The frame dictionary contains exactly these keys.

| key | value at tick k |
|---|---|
| k | integer tick |
| enc | float64 four-vector of current encoder measurements. A missing side has NaN for both its entries. |
| imu | float64 four-vector of current inertial readings of relative angle and rate, in the same order as enc. Each side may be missing as a pair of NaNs. |
| emg | float64 two-vector of simulated activation-envelope readings in instrument units. A missing entry is NaN. |
| optic | float64 four-vector of current true anatomical state through tick 299, then None |
| u | float64 two-vector of normalized delivered torque at k, available before the request |
| limit | integer preset per hip in Nm. Actual torque is limit times u. |
| d | constant integer motor queue length in ticks (2 or 3) |
| g | constant motor response fraction in [0.5,0.7] |

The fixed actor uses two past state frames, current state and three past actor outputs, in oldest-first order within each group. Its past outputs are the actor's own raw results, independent of motor requests, applied torque and preset. Zero-pad both histories on trial start only. The independent clean comparator runs the same fixed ExoPolicy on true anatomical states of the actual coupled trajectory from k=0. Both actors advance on every tick, including fitting and transitions. Only the nominal output is given to drive. Your subclass has its own separate history if you use it.

## Actuation and limits

| ticks inclusive | preset | request accepted by motor |
|---|---|---|
| 0–119 | 0 | zero |
| 120–299 | 6 | clean comparator clipped to ±0.90 |
| 300–1299 | 10 or 15 | returned drive request |

At k=0,120,300 clear the queue and set delivered u to zero before sampling. Within a stage, for k after its first tick, u[k] equals (1−g) u[k−1] + g times the accepted request from k−1−d, using zero for requests before the stage. Thus a request first affects delivered torque d+1 ticks later. Body and strap states persist across transitions. The last requests need no padding beyond trial end.

All ticks, even with the motor overridden, require |estimated angle| ≤ 1.5, |estimated velocity| ≤ 10, |request| ≤ 0.95 and |request − nominal| ≤ 0.60 componentwise. From k=300 the absolute first difference of each request must be ≤ 0.40 per tick with previous request defined as zero at k=300. The tolerance is 1e−7 on request versus nominal, 1e−8 on request magnitude and difference, and zero on state bounds. No clipping of a submitted violation. Failure of any bound, malformed output, crash or timeout fails the task.

## Plant and uncertainty envelope

The simulator is a reduced sagittal model. Parameters and time courses vary between trials. These physical conventions describe the input family. Hidden parameters are never extra inputs.

* The two columns of hips.txt are a reference stride in radians sampled at phase fractions i/100 for i=0..99, periodic without duplicated endpoint. The unloaded motion uses the centered first six Fourier harmonics, with independent scaling (about 0.7–1.05), neutral offsets of 0.10–0.17 rad, and smoothly varying stride amplitude and relative phase. Shared cadence is roughly 0.65–1.32 cycles/s with ramps, reversals of speed trend and oscillations. The initial phase is unknown. After optical loss add a changing neutral posture per hip (up to ±0.067 rad, smooth shifts over 0.64–1.13 s). Angular velocity includes the derivatives of phase, amplitude and posture. Interlimb offsets can change by several hundredths of a radian of stride phase. The two columns already include the alternating gait.
* Anatomical state adds a torque-dependent displacement and velocity to that motion. Nominal per-side rotational inertia is 1.65 kg m² (range 1.3–2.3), damping 24 Nm s/rad, stiffness 170–220 Nm/rad, plus a 13 Nm/rad spring opposing right-minus-left displacement. Applied torque is partially opposed by a slowly changing fraction (0.18–0.46) of a first-order filtered torque. The filter advances first using 0.02/0.18 of the current torque innovation. Use the physical convention that acceleration at k changes velocity over one tick, then the updated velocity changes displacement. These states start at zero. Current delivered torque affects anatomical motion starting next tick. Specifically, with filtered torque f, displacement b and added velocity y, update f ← f + (0.02/0.18)(T−f), then y_i ← y_i + 0.02 (T_i − beta_i f_i − 24 y_i − K_i b_i − 13 (b_i−b_j))/I_i simultaneously for both sides, then b ← b + 0.02 y. Here j is the other hip, beta is opposition, K stiffness, I inertia. State q,w equals unloaded angle and rate plus b,y before these updates.
* Encoders have a common angle/rate scale per side (0.94–1.09), angle offsets up to 0.07 rad and slow additional slip up to 0.014 rad. Strap deformation adds to the scaled angle and its backward difference divided by 0.02 adds to the scaled velocity. Slip itself does not enter the rate channel. Deformation starts at zero before tick 0 and updates **at** the current tick as a first-order response to actual torque times compliance. The fraction retained from the previous tick is 0.3–0.7. Initial compliance is 0.005–0.013 rad/Nm and may drift by up to 40% after optical loss. Additional cuff migration after optical loss contributes a separate angle offset of up to ±0.055 rad with transitions over 0.06–0.18 s. Like slow slip, this does not enter the rate. Re-seating can also multiply the drifting compliance by 0.69–1.31 over 0.10–0.30 s. There is no reset at preset changes. In symbols, with T = limit times u, deformation D[k] = rho D[k−1] + (1−rho) compliance[k] T[k]. Encoder means are scale q + offset + slip + migration + D and scale w + (D[k]−D[k−1])/0.02.
* Additive independent Gaussian encoder noise has standard deviations up to 0.006 rad and 0.19 rad/s. After optical loss there can also be short paired angle/rate glitches (up to 0.05 rad and 1.6 rad/s added per event, potentially overlapping) or missing samples for 2–6 consecutive ticks per event on either or both sides. There is no missing timestamp. The applied torque telemetry is exact.

## Effort and auxiliary instruments

All gains, offsets and mixing coefficients below are unknown and constant within a trial. Noise is additive, independent, zero-mean Gaussian before artifacts. Missing observations never suspend the physical updates. Calibration data through k=299 have noise but no glitches or missing samples.

* The inertial unit measures anatomical q and w directly, each of the four components with its own multiplicative gain in [0.90,1.10], then bias within ±0.09 rad or ±0.20 rad/s, then noise of standard deviation 0.015 rad or 0.112 rad/s. Cuff deformation and migration do not enter this channel.
* The dimensionless recruitment fraction h per hip equals 1 through fitting and pilot. Afterward it may vary between 0.34 and 1. Changes between plateaus are smooth half-cosine transitions over 0.36–0.82 s. Sides can unload together or in alternation. The change times and levels are unknown. There is no fixed relation to posture or cuff motion. The simulator treats h as the fraction of full assistance appropriate before motor unloading. Only the evaluator sees h.
* The activation proxy uses true current anatomical velocity w and motor torque T in Nm. With side-specific unloading coefficient L in [0.22,0.50], define x = max(0.03, h (0.35 + 0.65 min(1, |w|/2)) − L |T|/15). Set v[−1] = 0 and v[k] = 0.52 v[k−1] + 0.48 x[k] without stage resets. For side i with opposite side j, emg mean = rest_i + gain_i (v_i + leak_i v_j). Rest is in [0.01,0.16], gain in [0.72,1.36], leak in [0.02,0.19]. Noise standard deviation is 0.041. These synthetic envelope readings are unrectified after measurement noise and can be negative.
* Post-pilot inertial bursts can add up to ±0.075 rad and ±0.78 rad/s together for 2–6 ticks. Activation artifacts can add up to ±0.35 for 2–5 ticks. Either instrument may lose a side for 5–13 ticks per event. Events can overlap, including across sensors. All artifact bounds are per event.

## Scoring

Score k=315..1299 inclusive. Earlier frames affect the whole closed loop and are checked for all applicable bounds. For each trial let E be the unweighted arithmetic mean over all 985 ticks and both hips, including missing-encoder ticks. Let q,w be true angle and velocity, Q,W the estimates, a the clean comparator output, u the delivered normalized torque, c the submitted request, h the true recruitment fraction and r = h times the true w/2 clipped to [−1,1] (clip before multiplication). Use pointwise arithmetic before averaging. The following five losses are minimized.

| loss | definition | pooled ceiling | each trial ceiling |
|---|---|---:|---:|
| anatomical error (rad) | sqrt(E[(Q−q)² + 0.01 (W−w)²]) | 0.0096 | 0.01125 |
| actor fidelity | sqrt(E[(u−h a)²]) | 0.123 | 0.143 |
| braking power reserve (W/Nm) | E[max(0, 0.40 abs(u) − u w)] | 0.00476 | 0.00571 |
| regularized assistance loss | E[0.15 (u−r)² + 2 max(0, abs(u)−0.80 h)²] | 0.00605 | 0.00855 |
| request variation | sqrt(E[(c[k]−c[k−1])²]) | 0.079 | 0.0915 |

Braking uses the worst opposing power within ±0.40 rad/s of the anatomical velocity, divided by preset torque. Zero contributions stay in the denominator. The assistance loss penalizes insufficient assistance as well as saturation. At the first scored tick use the actual request at 314. Pool by averaging the 36 trial losses **after** any square root. Compare unrounded values with inclusive ceilings, without tie breaking or score tolerance. Reward is 1 only if all pooled and all individual bounds and interface checks pass. Otherwise reward is 0.

## Additional mandatory checks

* The fixed actor must remain unchanged, including its output on independent input sequences (absolute tolerance 1e−7). The controller must initialize without arguments and respect all interface and hard bound checks on short probes as well as full trials.
* Two 420-tick, steady 0.95 Hz trials with initial phases separated by half a cycle, amplitude 0.90, neutral 0.13 rad and full effort must produce different responses. On ticks 320–419 the RMS difference over both hips must exceed 0.15 rad for estimated angles and 0.25 for requests. Probes of the same input prefix through tick 350 with different subsequent artifacts must give exactly equal states and requests on that prefix. Repeating the first trial after the suite must reproduce all states and requests to absolute tolerance 1e−12.
* Short probes can include maximum encoder glitches followed immediately by six ticks of bilateral encoder loss. The five losses apply only to full trials.
* Total wall time for all checks is at most 560 seconds within the 600-second verifier allowance. The sum of verifier and controller process peak resident sizes must be at most 3072 MiB (Linux ru_maxrss in KiB divided by 1024). The environment provides two CPU cores, no GPU and 4096 MiB RAM. All checks are mandatory.

