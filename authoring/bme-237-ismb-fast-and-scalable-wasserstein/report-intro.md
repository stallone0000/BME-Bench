# Round 1 engineering report

## What changed

The previous solver recovered a static rank-dependent Hill field from each plate. Round 1 keeps the same editable module and array layout so that this solver can run unchanged. The target is now the irrevocable **end** of each of five intervals. The assay samples a destructive replicate partway through the interval. Residual drug, lagged activity and accumulated conversion persist across washout and rechallenge. Fixed substrate capacity and nonnegative conversion constrain every later submission. The order and positivity checks operate on the actual transported 48-marker vectors.

Each true gate contributes to two recorded barcode populations. Their histograms include events from the previous acquisition with the previous dose mixture and retain their original bin indices. This couples two biological populations and two acquisition times in addition to nine concentration tracks, four of which are never read. The instrument models, intervals and hard barriers are benchmark extensions on synthetic data. No patient records or clinical validation are involved.

The upstream commit and paper mapping are in PROVENANCE.md. The source Cayley transforms, grouped sort and LBNN forward pass produce the dual score. Autograd supplies its negative gradient. Geometry.transport applies cell distances to that direction. The verifier runs its own Geometry instance, calls the transport method and re-evaluates the potential on marker tensors to score order and detector probabilities. The conditional perturbation map remains the computational task.

## Causality and constraints

The trusted parent streams one NPZ packet over a pipe and reads exactly 322,560 bytes of float64 distances before releasing the next. It evaluates the committed field immediately. Each instance spans one plate only. No future input files exist in the staged workspace. Frozen source hashes are checked before a separate unprivileged Python process starts from an empty directory. Only the editable distance module is included alongside the five frozen files. No supplied solution, control or test directory is readable by that child in these runs.

One suite has 24 plates, 120 submissions, 13,440 gate-intervals and 4,838,400 cell-dose distances. The six physical checks cover lower and upper conversion bounds, temporal irreversibility, dose order, marker positivity and phenotype order. All must pass on every array within 1e-8. Format, finite values, stream completion and resources are mandatory. Discrete constraints have no percentage allowance. The other 54 checks consist of 48 regime ceilings and six pooled RMS ceilings.

## Reference and calibration

The reference integrates the drive, relaxation and conversion process, differentiating both the aliquot observation and the propagating end state. It retains only the received prefix. It fits four smooth log profiles per gate by regularized Fisher scoring with pairwise damping. A joint likelihood accounts for both true populations contributing to each barcode. Analytic Gaussian bin sensitivities feed the joint Jacobian. The per-rank projection preserves dose order, then pointwise maxima with the committed field enforce time order. The diagnostic read at the endpoint is evaluated on a clean detector law, independent of contaminated count noise.

A pilot showed that modest barcode interference left several operating conditions easy to demultiplex separately. Raising partner contributions to stress weak barcode separation and using three independent replicates per condition made the loss of covariance consequential. The development pilot used vectorized Gaussian integration. The final implementation fuses bin integration and derivatives in a compiled loop and limits internal BLAS fan-out. The two implementations agree closely on development data. The calibration receipts in logs-r1/calibration predate scoring and used placeholder limits for measurement only. They are excluded from the acceptance runs below.

The 54 ceilings were frozen from the development pilot by dividing each error by 0.805 and rounding to five decimal places. The independent validation root was then drawn from system randomness and persisted in logs-r1/validation-root.txt. Only the root constant changes for validation. No validation error entered calibration. Run python3 -B calibrate-r1.py to check the thresholds. Margin is 100 × (1 − error / ceiling). The strongest per-metric regime constraint is the one with the smallest relative margin.

The exact original module was recovered by replaying the four edits, matching the entire pre-final source to the recorded listing at step 45, then applying the recorded final edit. The verifier of that reconstruction and its digest are in a-controls/r0_winner and logs-r1/recovery.log. The formal Docker run installs that module without edits.
