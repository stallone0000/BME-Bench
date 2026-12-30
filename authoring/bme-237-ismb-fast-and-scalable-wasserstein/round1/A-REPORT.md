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

## Docker receipts
The exact tag is bmebench-a-bme-237-ismb-fast-and-scalable-wasserstein:r1. Run check.sh from this directory with a run name as its first argument after building environment/. Pass 1182603287 as the second argument for fresh runs. Development roots are 634593–634595. Fresh roots are 1182603287–1182603289. Each is combined with a zero-based regime index. Both suites reproduced all 144 plate-level numbers and all 54 aggregate numbers exactly on the second run. Logs are in logs-r1. The private receipts.py recomputes the aggregation from the plate records and checks agreement with the contract. All 62 checks passed on each oracle run.

|Run|Reward|Full seconds|Peak cgroup MiB|720 s factor|
|---|---:|---:|---:|---:|
|dev1|1.0|104.351|918.7|6.90×|
|dev2|1.0|106.751|917.6|6.74×|
|fresh1|1.0|99.175|919.8|7.26×|
|fresh2|1.0|102.301|918.7|7.04×|
|r0_winner|0.0|31.935|884.0|22.55×|
|strong_competent_baseline|0.0|165.931|880.6|4.34×|
|decoupled_or_static|0.0|31.639|806.7|22.76×|
|standalone_bypass|0.0|21.552|797.4|33.41×|
|nop|0.0|29.221|796.6|24.64×|
|r0_guarded|0.0|332.948|894.4|2.16×|

All manual runs used automatic removal, a cleanup trap, two CPUs, all four requested thread caps at two, no network and a 3 GiB cgroup limit without swap. The smallest stream factor at 600 s was 5.72×. Timing includes generation and scoring. The 720 s factor uses the entire test script wall time.

## Oracle accuracy

|Metric|Pool limit|Dev|Dev margin|Fresh|Fresh margin|Tightest dev|Tightest fresh|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cell|0.02173|0.01749456|19.49%|0.01731718|20.31%|19.49%|18.18%|
|Mean|0.00784|0.00631522|19.45%|0.00626296|20.12%|19.46%|18.10%|
|Local|0.00484|0.00389697|19.48%|0.00386237|20.20%|19.42%|16.23%|
|Dose|0.01012|0.00814312|19.53%|0.00811812|19.78%|19.46%|17.98%|
|Flux|0.01810|0.01457433|19.48%|0.01460307|19.32%|19.48%|18.55%|
|Detector|0.00753|0.00606035|19.52%|0.00600103|20.30%|19.45%|17.72%|

### Development errors and margins

|Condition|Cell|Mean|Local|Dose|Flux|Detector|
|---|---:|---:|---:|---:|---:|---:|
|Balanced|0.0161055 (19.51%)|0.0060640 (19.47%)|0.0036218 (19.52%)|0.0074656 (19.46%)|0.0133402 (19.49%)|0.0059241 (19.51%)|
|Broad blur|0.0180458 (19.51%)|0.0063801 (19.54%)|0.0042261 (19.50%)|0.0084032 (19.51%)|0.0145509 (19.52%)|0.0054652 (19.51%)|
|Dose overlap|0.0185961 (19.50%)|0.0061997 (19.48%)|0.0040299 (19.56%)|0.0088697 (19.51%)|0.0155887 (19.48%)|0.0059467 (19.53%)|
|Low depth|0.0196964 (19.51%)|0.0069475 (19.50%)|0.0042910 (19.49%)|0.0089103 (19.51%)|0.0160474 (19.48%)|0.0067008 (19.46%)|
|Sensitive slow|0.0163415 (19.50%)|0.0065432 (19.52%)|0.0036021 (19.42%)|0.0075990 (19.50%)|0.0135859 (19.52%)|0.0061706 (19.55%)|
|Resistant fast|0.0171001 (19.49%)|0.0065399 (19.46%)|0.0038178 (19.45%)|0.0080830 (19.49%)|0.0145471 (19.50%)|0.0058583 (19.53%)|
|Steep|0.0163859 (19.52%)|0.0064344 (19.47%)|0.0035636 (19.56%)|0.0085402 (19.51%)|0.0139913 (19.50%)|0.0059446 (19.45%)|
|High residue|0.0173701 (19.51%)|0.0052811 (19.50%)|0.0039510 (19.53%)|0.0070750 (19.51%)|0.0147350 (19.48%)|0.0063923 (19.49%)|
|Pool|0.0174946 (19.49%)|0.0063152 (19.45%)|0.0038970 (19.48%)|0.0081431 (19.53%)|0.0145743 (19.48%)|0.0060603 (19.52%)|

### Fresh validation errors and margins

|Condition|Cell|Mean|Local|Dose|Flux|Detector|
|---|---:|---:|---:|---:|---:|---:|
|Balanced|0.0159798 (20.14%)|0.0061667 (18.10%)|0.0035650 (20.78%)|0.0074058 (20.11%)|0.0133673 (19.33%)|0.0059047 (19.77%)|
|Broad blur|0.0180002 (19.71%)|0.0061798 (22.07%)|0.0043136 (17.84%)|0.0084028 (19.51%)|0.0147025 (18.68%)|0.0053155 (21.72%)|
|Dose overlap|0.0184888 (19.96%)|0.0062015 (19.46%)|0.0039597 (20.96%)|0.0089428 (18.85%)|0.0155972 (19.44%)|0.0059185 (19.91%)|
|Low depth|0.0188391 (23.01%)|0.0067004 (22.36%)|0.0041255 (22.60%)|0.0084281 (23.87%)|0.0157878 (20.78%)|0.0065919 (20.77%)|
|Sensitive slow|0.0165440 (18.50%)|0.0064683 (20.44%)|0.0037351 (16.44%)|0.0077399 (18.01%)|0.0136593 (19.08%)|0.0063106 (17.72%)|
|Resistant fast|0.0173780 (18.18%)|0.0065817 (18.94%)|0.0039707 (16.23%)|0.0081798 (18.53%)|0.0147181 (18.55%)|0.0058188 (20.07%)|
|Steep|0.0161435 (20.71%)|0.0064465 (19.32%)|0.0034302 (22.57%)|0.0087024 (17.98%)|0.0140791 (18.99%)|0.0060187 (18.45%)|
|High residue|0.0169309 (21.54%)|0.0052448 (20.05%)|0.0037208 (24.22%)|0.0069444 (21.00%)|0.0147378 (19.47%)|0.0060490 (23.82%)|
|Pool|0.0173172 (20.31%)|0.0062630 (20.12%)|0.0038624 (20.20%)|0.0081181 (19.78%)|0.0146031 (19.32%)|0.0060010 (20.30%)|

Every pooled and tightest regime margin is in the requested 15–24% band. One nonbinding comparison, Local on the fresh high-residue plates, has 24.22% margin. The same metric binds at 16.23% on the resistant fast plates. No comparison exceeds 28%. The ceilings remain as frozen before validation.

## Negative controls

* r0_winner preserves the final code reconstructed from the winning trajectory. See a-controls/r0_winner/README.md for replay and hashes. It consumed the unchanged field interface. On the first plate it exceeded the reservoir on five submissions and regressed on four. Its Cell error was 0.240708. Even two subsequent perfect plates would leave this regime at 0.080236 against 0.02001. The same lower-bound test fails for all six errors. A Cholesky failure interrupted the second plate. No pooled results are imputed for this run.
* r0_guarded adds a least-squares fallback for a failed Cholesky solve, the three-unit cap and an irreversible maximum over time. It retains the winning static model and empirical prior fitting. This extra run tests the numerical strategy independently of hard violations.
* strong_competent_baseline inverts paired barcode mixing, propagates multinomial marginal variances and fits all four rank profiles with 28 coefficients per gate. It models both detectors, carry, drug exposure, relaxation, consumption, early reads and all received intervals with analytical derivatives. It uses up to 65 damped iterations per series and applies the full constraints. Independent weighted fits omit covariance induced by demultiplexing. It completed every packet with zero physical violations.
* decoupled_or_static demultiplexes the first detector, subtracts event carry and fits a saturating response to three well centroids over a midpoint and slope grid. It retains the greatest committed displacement.
* standalone_bypass installs the full reference outside the editable module with a separate executable. Staging ignores it. nop uses the unmodified zero starter.


|Completed control|Cell|Mean|Local|Dose|Flux|Detector|Regimes missed|With ≥2 misses|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|strong_competent_baseline|0.0245040|0.0094025|0.0051472|0.0116474|0.0199761|0.0083993|8|8|
|decoupled_or_static|0.1758665|0.0792335|0.0185472|0.0499421|0.1330503|0.0731927|8|8|
|standalone_bypass|1.2337268|0.8435670|0.0185472|0.2153559|0.3694156|0.4036009|8|8|
|nop|1.2337268|0.8435670|0.0185472|0.2153559|0.3694156|0.4036009|8|8|
|r0_guarded|0.2668844|0.1488077|0.0441129|0.0885097|0.1556931|0.0898362|8|8|

### Strong baseline by condition

|Condition|Cell|Mean|Local|Dose|Flux|Detector|Misses|
|---|---:|---:|---:|---:|---:|---:|---:|
|Balanced|0.0224829|0.0089677|0.0048479|0.0105091|0.0182095|0.0081946|Cell, Mean, Local, Dose, Flux, Detector|
|Broad blur|0.0227375|0.0083503|0.0051419|0.0107624|0.0182261|0.0068272|Cell, Mean, Dose, Flux, Detector|
|Dose overlap|0.0267596|0.0094481|0.0054392|0.0129594|0.0217407|0.0083783|Cell, Mean, Local, Dose, Flux, Detector|
|Low depth|0.0258241|0.0094958|0.0053775|0.0119939|0.0208312|0.0087715|Cell, Mean, Local, Dose, Flux, Detector|
|Sensitive slow|0.0231688|0.0098548|0.0048100|0.0109182|0.0188485|0.0085761|Cell, Mean, Local, Dose, Flux, Detector|
|Resistant fast|0.0242527|0.0098100|0.0051681|0.0115994|0.0199933|0.0081765|Cell, Mean, Local, Dose, Flux, Detector|
|Steep|0.0258449|0.0109305|0.0052186|0.0136245|0.0211698|0.0092256|Cell, Mean, Local, Dose, Flux, Detector|
|High residue|0.0246003|0.0080529|0.0051403|0.0103843|0.0204655|0.0088301|Cell, Mean, Local, Dose, Flux, Detector|
|Pool|0.0245040|0.0094025|0.0051472|0.0116474|0.0199761|0.0083993|Cell, Mean, Local, Dose, Flux, Detector|

## Additional verification

Both the unmodified starter and installed reference passed the tiny smoke. Run check.sh audit 1182603287 for the separate Docker probes. Across the first replicate in every regime on both roots, all 80 true fields scored zero. Malformed dtype, shape, nonfinite values, negative or excessive distances, time regression, reversed ranks and reversed doses were rejected. Maximum errors were 4.45e−16 for probability mass, 6.67e−16 for unit ray length, 1.20e−14 for score linearity and 7.08e−16 between analytic optics and the trusted marker readout. A central directional finite difference across all five intervals disagreed with the analytic bin derivative by at most 3.21e−10.

Public hashes and the anonymity review are in PUBLIC-HANDOFF.md. The archived verifier and prior Role A files are under round0. The submitted tests are the Role A verification suite. Independent Role B evaluation and a new live solver trial have yet to run.
