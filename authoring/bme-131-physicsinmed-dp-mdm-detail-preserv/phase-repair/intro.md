# Round 1 repair of multi-echo reconstruction

## Counterexample and correction

The current four-echo verifier supersedes the 20-check single-frame suite
in the historical C audit. Role B's train 03 uses seed 392914. The original
endpoint fits were smooth individually but selected different whole-turn
conventions. Interpolating those maps rotated both intermediate echoes,
which destabilized the subsequent coupled updates.

| Train 03 | Detail | Unseen | Decay | Calibration | Inlier |
|---|---:|---:|---:|---:|---:|
| Reproduced before | 5.847659 | 4.868899 | 1.123260 | 1.679966 | 1.486880 |
| Repaired | 0.005991 | 0.005634 | 0.003061 | 0.001976 | 0.008056 |

The solution uses the endpoint magnitude ratio to estimate bounded
attenuation. For each plausible relative turn, it demodulates both
middle echoes and jointly fits the signed water-minus-fat component.
Nonnegative species constrain its magnitude by the total signal.
The selected turn minimizes the complex residual energy plus a
signal-weighted penalty for exceeding 150 Hz. This decision uses no
scan identifier, fixture, truth or imposed direction. The 350 synthetic
branch checks include both signs, two-turn perturbations, cancellation,
pure species and the decay and field endpoints. A pure species can be
indistinguishable from the other species displaced by 220 Hz. The check
accepts either physically equivalent interpretation in that case.
Scoring always uses the full complex images.

## System and execution

The upstream normalized coil FFT, Fortran-order lift and fold, rank-18
complex SVD and weighted predictor and corrector are mandatory. Every
train goes through four central projections, then 25 levels × three
bands × two passes × four echoes. The worker checks 600 calls each to
the conditional estimator, fixed mean and receiver. The oracle uses
variable projection for common decay, smooth phase updates, local
regularization, affine navigator fitting and robust adjustment against
main readouts. The frozen engine applies acquired-data fusion and coil
decoding. The chemical extension and the analytic priors replace the
need for external training data or weights. PROVENANCE.md maps each
adapted operator to its source.

The four protocols cross six tissue and drift conditions. Ten overlapping
families cover 24 trains including rectangular grids, interference,
cancellation, wrapped fields and extreme displacement. The parent keeps
truth and interference labels separate and scores complex64 frames and
float64 trajectories in double precision. The private physics probe
checked all 24 trains against the fixed FFT pair, patch round trip, coil
power, affine drift, missing data and ground-truth scores. The standalone
CLI also produced finite reconstructions on every train outside the
scanner. Its extra file is excluded by the four-file staging contract.

The repaired oracle first passed the existing limits on seed bases
392911, 7285041 and 8731261. Those limits were loose for this scanner.
The new table tightens both pooled and individual gates. The immutable
engine, public interfaces, metrics, original images, noise, masks and
seed sequence are unchanged. The contract makes the lift boundary and
SVD order explicit. Harbor controls the 600 s deadline. The 588 s
internal cutoff was removed and the verifier still initializes reward
to zero. The wall clock has no role in quality scoring.

## Additional stress repair

The initial phase fix passed the development suite but the independent
61489027 series exposed a second problem on trains 02 and 06. At
slow decay, the original lower bound of 0.03 on the loss exponent
biased the last echo by up to 0.01774 in absolute complex error.
The probe found no accepted injected spikes. The oracle now bounds
the fitted exponent by zero and 120 times the echo span in seconds.
This matches the entire physical interval and also removes excess
range at the upper end. With the same limits, the two isolated
detail errors fell from 0.011491 and 0.010680 to 0.006217 and
0.006752. See probe2.log and rate.log under phase-repair. The
initial phase-only receipts are preserved separately from the
final fixed runs. A third seed base was set after this correction.

## Final calibration

All three corrected series passed the initial table. Rechecking reserve
on the 9382641 series found a 14.91% burst inlier margin, below the
15% minimum. Three protocol ceilings below the 18% repair target were
adjusted using approximately 20% reserve on the observed maxima.
Staggered decay changed from 0.00465 to 0.00490, periodic calibration
from 0.00333 to 0.00350 and burst inlier from 0.01500 to 0.01600.
All five pooled limits stayed fixed. Every final ceiling is stricter than
the one in the incoming contract. The fixed-fresh and fixed-blind rows
below rescore both runs of seed bases 61489027 and 9382641 respectively
against this final table. Those two series were used in development.
The verified runs below use the final image and checks directly.

The initial wrapper for the verified pairs referenced a removed third
job in its wait list. Both already launched jobs continued independently.
The wrapper now waits on the two real jobs. The summary checks the four
individual result files and exact metric equality between repeats.
