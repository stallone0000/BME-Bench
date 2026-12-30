# Streaming reconstruction after the independent motion audit

## Defect and controlled replay

Role B's frozen 160-session stream is the development suite. The generator is byte-identical. The old estimator penalized third differences heavily and compared that estimate with a sinusoidal trajectory. Bounded increments can reverse at every beat. This biased the orientation used to split the two amplitudes, which in turn biased contraction, the electrical anchor, propagated load and the voltage trajectory.

The Docker replay in `motion/reproduce` missed 30 of 30 original accuracy limits, with all 160 outputs valid. The repaired estimator in `motion/pilot805173` passed all 30 before any limits changed. Both runs used the original verifier in `motion/original`. Pooled errors in axis order were 2.819982, 4.374976, 3.126182, 0.0395782, 0.00792458, 0.101041 before and 1.106954, 1.667036, 1.293675, 0.0156748, 0.00323747, 0.0421916 after. The smallest original margin was 6.91% on Reflection waveform RMSE, so the original caps did not provide the requested reserve.

## Signal path

* Each session spans 48 beats. The decoder estimates common spatial motion and receiver variances, fits coded gain and dispersion pilots, retains unswitched banks, and changes spatial precision during receiver bursts. Matched responses and ordered path selection associate primary packets with closures.
* The estimator now interpolates each orientation profile near its maximum. Curvature sets the measurement weight against a weak first-difference penalty, reset at each epoch. It refines fractional times, subtracts overlapping reflections, and repeats the fit with both vibration profiles. The inverse mechanical recurrence carries filling and load through all four epochs. There is no fit to a frequency or use of session identity.
* The parent advances the generator only after copying each complete response. A separate unprivileged process per session runs both PyTorch heads. The parent checks coordinates, spacing and output validity, and independently drives the vendored PQRST oscillator for predictions and targets. The 199 Euler steps and interval-dependent assembly determine the T, waveform, cycle and peak errors. Replacing the heads with a separate predictor leaves the required calls unanswered. The forked worker limits ordinary data access but is not a hardened sandbox for hostile native code.
* This is a calibrated displacement phantom with simulated electrical ground truth. It makes no patient or diagnostic claim. The numerical equivalence check in `motion/tail/audit.log` executed the pinned upstream function bodies against the public source and found exact equality across 81 × 200 trajectory samples. Trusted modules match the public files byte for byte.

## Regimes and calibration

Recovery adds a decaying transient, Alternans alternates contraction, Reflection always adds a delayed return under fast pacing, and Reposition resets direction near opposite extrema. Four disjoint groups of 40 retain all original family checks. Eight additional overlapping groups test sparse and dense contamination, fast and long pacing and their four intersections. The 160 sessions count once each in pooled means. The 12 regime checks per axis thus share observations. No independent sample count is claimed for overlaps.

## Calibration history

The five timing and voltage axes retain their definitions. Calibration included the original 805173 stream, 1846037, 7209381 and exploratory streams 96420831 and 73104892. The latter two became calibration data after preliminary Fast dense Peak and Fast sparse T margins of 13.68% and 14.77%. The timing and voltage ceilings target 20.9% around calibration averages with range adjustments and rounding.

The original Peak statistic selected a single beat out of 48. On independent 160-session panels it was sensitive to a few large errors. Adjusting three caps after testing 21451109, 61737944, 93028451 and a mixed motion probe did not stabilize the statistic. In the next three panels, one Reflection Peak margin was 14.50%, one Recovery Peak margin was 14.74% and one Fast sparse Peak margin reached 28.51%. The related receipts are in motion/locked. All of those panels are exploratory.

The final Peak gate averages the largest eight absolute relative errors per session, retaining the worst beat and giving equal weight to the worst sixth of the session. This assesses recurrent peak distortion. An isolated outlier has less influence than under the single maximum. No beats are omitted from the other axes. Peak calibration uses 805173, 42177839, 64918327 and 87133593 with caps set from the group means at a 20.2% target reserve. The supplemental probe in motion/mixed used 42177839 with irregular walks, near-limit reversals, noisy ramps and smooth sinusoids. The final mixed replay is separate from the calibration run using the standard generator at this seed.

Before validation, motion/tail/plan.txt specified three fresh independent roots 56017143, 27196374 and 41956278. Each panel runs the full 160-session verifier and must pass independently. Stress means cover 480 sessions with equal weights within each regime. Individual panel ranges are reported separately. Headroom is 100 × (1 − mean / cap). R, RR and T use ms, Wave and Cycle use mV and Peak is fractional.

The original serial verifier took 125–134 seconds under contention. The revision uses both allocated CPUs. Two trusted supervisors run 80 independent sessions each and combine only metrics and status records, preserving the per-session protocol and readout batches.
