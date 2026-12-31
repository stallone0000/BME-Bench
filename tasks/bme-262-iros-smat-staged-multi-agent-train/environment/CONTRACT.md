# Bilateral encoder compensation and motor timing

## Integration

The evaluation imports `Controller` from `/workspace/exo_policy.py`. Replace the starter subclass below the line `# Compensation extension`. Keep that line, the entire file prefix, `net.npy` and `hips.txt` byte-identical. Keep Controller a subclass of ExoPolicy. Helpers below the line and local Python modules in /workspace are allowed. Use the installed CPU Python stack. The working directory is /workspace. Runs are offline. No external state, test inspection, process interaction, modifications to the runtime, assessor or fixed actor, or information from other trials. Use deterministic calculations.

For each of 12 independent trials the harness constructs `Controller()` with no arguments. It invokes two methods once each, in order, at each zero-based tick k from 0 through 1299. Time is 0.02 k seconds. Each call must finish before the next observation becomes available.

* `estimate(self, frame)` returns a length-4 real vector of current anatomical angles and angular velocities.
* A separate fresh ExoPolicy per trial consumes this estimate with `step(*state)`. The nominal output is its own unmodified normalized command.
* `drive(self, frame, state, nominal)` receives the same dictionary, a copy of the estimate, and the nominal two-vector. Return a length-2 real vector of normalized motor requests. Treat inputs as read-only. Each return must convert to a finite float64 NumPy array with shape (4,) or (2,) respectively.

All paired quantities are right then left. All four-vectors are [right angle, left angle, right velocity, left velocity]. Zero is neutral sagittal hip angle. Flexion is positive for angle (rad), angular velocity (rad/s) and torque (Nm). There is no angular wrap. A positive torque times a positive velocity delivers positive work. Paired channels share a clock. The frame dictionary contains exactly these keys.

| key | value at tick k |
|---|---|
| k | integer tick |
| enc | float64 four-vector of current encoder measurements. A missing side has NaN for both its entries. |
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

* The two columns of hips.txt are a reference stride in radians sampled at phase fractions i/100 for i=0..99, periodic without duplicated endpoint. The unloaded motion uses the centered first six Fourier harmonics, with independent scaling (about 0.7–1.05), neutral offsets of 0.10–0.17 rad, and smoothly varying stride amplitude and relative phase. Shared cadence is roughly 0.65–1.32 cycles/s with ramps, reversals of speed trend and oscillations. The initial phase is unknown. Angular velocity includes phase rate and amplitude changes. Interlimb offsets can change by several hundredths of a radian of stride phase. The two columns already include the alternating gait.
* Anatomical state adds a torque-dependent displacement and velocity to that motion. Nominal per-side rotational inertia is 1.65 kg m² (range 1.3–2.3), damping 24 Nm s/rad, stiffness 170–220 Nm/rad, plus a 13 Nm/rad spring opposing right-minus-left displacement. Applied torque is partially opposed by a slowly changing fraction (0.18–0.46) of a first-order filtered torque. The filter advances first using 0.02/0.18 of the current torque innovation. Use the physical convention that acceleration at k changes velocity over one tick, then the updated velocity changes displacement. These states start at zero. Current delivered torque affects anatomical motion starting next tick.
* Encoders have a common angle/rate scale per side (0.94–1.09), angle offsets up to 0.07 rad and slow additional slip up to 0.014 rad. Strap deformation adds to the scaled angle and its backward difference divided by 0.02 adds to the scaled velocity. Slip itself does not enter the rate channel. Deformation starts at zero before tick 0 and updates **at** the current tick as a first-order response to actual torque times compliance. The fraction retained from the previous tick is 0.3–0.7. Initial compliance is 0.005–0.013 rad/Nm and may drift by up to 40% after optical loss. There is no reset at preset changes.
* Additive independent Gaussian instrument noise has standard deviations up to 0.006 rad and 0.19 rad/s. After optical loss there can also be short paired angle/rate glitches (up to 0.05 rad and 1.6 rad/s added per event, potentially overlapping) or missing samples for several consecutive ticks on either or both sides. There is no missing timestamp. The applied torque telemetry is exact.

## Scoring

Score k=315..1299 inclusive. Earlier frames affect the whole closed loop and are checked for all applicable bounds. For each trial let E be the unweighted arithmetic mean over all 985 ticks and both hips, including missing-encoder ticks. Let q,w be true angle and velocity, Q,W the estimates, a the clean comparator output, u the delivered normalized torque, c the submitted request, and r the true w/2 clipped to [−1,1]. Use pointwise arithmetic before averaging. The following five losses are minimized.

| loss | definition | pooled ceiling | each trial ceiling |
|---|---|---:|---:|
| anatomical error (rad) | sqrt(E[(Q−q)² + 0.01 (W−w)²]) | 0.0151 | 0.0165 |
| actor fidelity | sqrt(E[(u−a)²]) | 0.134 | 0.160 |
| braking power reserve (W/Nm) | E[max(0, 0.20 abs(u) − u w)] | 0.00270 | 0.00395 |
| regularized assistance loss | E[0.15 (u−r)² + 2 max(0, abs(u)−0.80)²] | 0.00975 | 0.01285 |
| request variation | sqrt(E[(c[k]−c[k−1])²]) | 0.107 | 0.1235 |

Braking uses the worst opposing power within ±0.20 rad/s of the anatomical velocity, divided by preset torque. Zero contributions stay in the denominator. The assistance loss penalizes insufficient assistance as well as saturation. At the first scored tick use the actual request at 314. Pool by averaging the 12 trial losses **after** any square root. Compare unrounded values with inclusive ceilings, without tie breaking or score tolerance. Reward is 1 only if all pooled and all individual bounds and interface checks pass. Otherwise reward is 0. The evaluation process has 560 seconds for the whole suite within the 600 second verifier allowance.
