# Motor imagery augmentation under subject shift

## Submission boundary

Complete `recover(scalp, fields, subject)` and `confidence(train, labels, source)` in `runner.py`. Everything through the newline ending `# === submission ===` and the file `gate.py` must remain byte-identical. Helpers and imports may follow the marker. Only this module is copied to an isolated working directory. Use installed CPU Python packages. No external files, network, process inspection, test access, side effects or communication between calls. Inputs are read-only NumPy arrays. Return finite floating NumPy arrays, converted to float64 for evaluation. Work deterministically using only the arguments of each function. No separate entry point is called.

Each call covers a complete offline pool. Both epochs and all trials of the current pool are available together. There is no future pool access or streaming latency. The second call receives the first result as `source`. Nominal generator labels, uncorrupted candidate signals, true candidate labels, validation and test data are withheld. No participant crosses partitions. The smoke check uses smaller arbitrary arrays for shape and import checks only.

## Signal model and coordinates

Each graded pool has N = 192 trials, G = 8 subjects and 24 trials per subject, in mixed order. Indices start at zero.

|Argument|Shape|Meaning|
|---|---|---|
|scalp|N × 2 × 10 × 128|float64 measured potential in µV, ordered by trial, epoch, electrode, sample|
|fields|G × 10 × 4|float64 nominal dimensionless scalp projections, unit Euclidean norm per column|
|subject|N|integer index into fields|
|train|18 × 2 × 2 × 2 × 128|float64 clean reference source signals from three separate subjects, in the same convention as the requested reconstruction|
|labels|18|integer hand labels, 0 left and 1 right, at least five of each|

Epoch 0 spans [−1,0) s and epoch 1 spans [0,1) s relative to cue onset. Sample k is at epoch start plus k/128 s. The two segments are independent realizations conditional on physiology. Each epoch has its own periodic spectral boundary. No taper, overlap, guard samples, padding, resampling or time shift is applied to the target. All ten electrodes have a common external reference. Consecutive pairs are frontal, frontocentral, central, centroparietal and parietal, left then right within each pair. Projection columns are left motor, right motor, posterior and frontal respectively. Column polarity fixes source polarity.

The phantom uses instantaneous linear superposition. Each motor column carries the sum of its two band signals. Projection errors are subject-specific, on the order of a few hundredths per coefficient. Motor band powers vary across subjects, trials and sides. The cue generally suppresses contralateral activity more strongly, with shared engagement, trial fluctuations and occasional reversals. Typical baseline source RMS amplitudes are around 1 µV for mu and somewhat lower for beta. These are stochastic rhythms with spectral peaks and variable bandwidth within the specified supports. Background activity includes a posterior alpha rhythm, frontal ocular transients, two spatially coherent broadband muscle components with subject-specific projections and changing activation, and electrode-dependent broadband noise. A contact disturbance may also cause a localized oscillatory burst with broadband contamination on one electrode per epoch. These components can overlap motor activity in space, frequency and time. The 12 recording regimes vary their strengths, projection uncertainty, cue separability and label error rates. Clean references follow the same cortical conventions as the pool and contain no artifact channels.

## Required outputs

* `recover` returns (N,2,2,2,128) in µV, ordered by trial, epoch, band, motor side, sample. Band 0 is mu, positive integer bins 8 through 13 Hz inclusive. Band 1 is beta, bins 16 through 26 Hz inclusive. Side 0 is left cortex, side 1 right cortex, irrespective of imagined hand. The target is the realized clean source waveform before scalp projection, including its actual sign, phase and gain. Every sample must have magnitude at most 100. For each waveform the absolute value of every out-of-band coefficient of the unnormalized 128-point real FFT must be at most 0.0001, including DC and Nyquist.
* `confidence` returns shape (N,), a probability in [0,1] of true **right-hand** imagery per trial. This is scored against latent hand labels, which can differ from the hidden proposed labels. Use the labeled references as the only supervised data.

## Fixed selection and downstream evaluation

The supplied code defines the feature and eligibility operators. Each epoch and band contributes the upper triangle (LL, LR, RR) of the symmetric matrix logarithm of the regularized second moment of the two motor signals. For a 2 × 128 matrix X, the moment is S = XXᵀ/127, regularized to 0.9 S + (0.1 u + 0.000001) I with u = trace(S)/2 for positive trace and u = 1 otherwise. Eigenvalues are floored at 1e−12 before natural logs. The feature F concatenates cue minus baseline triangles, mu then beta. No centering or off-diagonal rescaling is applied.

Predicted hand is 1 for p > 0.5 and 0 otherwise. Confidence is max(p,1−p). Among candidates agreeing with their proposed label, the cutoff is the 0.55 quantile of confidence by linear interpolation at zero-based sorted rank 0.55(m−1) for m agreements. Keep agreements at or above it. At least 16 must remain. Within each proposed class, higher confidence ranks first with smaller input index breaking ties. For each feasible k in {4,8,16}, the shortlist takes the first k per class, interleaved starting with class 0. Failure to produce at least one feasible balanced shortlist in any fold fails the task.

For scoring only, the fixed downstream decoder uses reference features and optionally one shortlist with its proposed labels. Let M₀,M₁ be the class means and Z the rows minus their respective means. For n total training rows, a trial's score is F (ZᵀZ/n + 0.12 I)⁻¹ (M₁−M₀), with the last vector a column. AUROC is the fraction of positive-negative trial pairs with higher positive score plus half credit for exact equality. Both held-out sets have both classes. Validation uses 128 clean trials from eight subjects. Test uses 192 from twelve others. The highest validation AUROC wins among reference only and feasible shortlists, with fewer synthetic trials winning ties. Deployment of a shortlist requires validation AUROC strictly above reference only plus 0.01. Otherwise the reference-only decoder is used. Test gain is deployed minus reference-only test AUROC on identical trials. Harm means gain strictly below −0.01.

## Binary grading

Every regime comprises eight independent folds. Compute each metric within a fold first. Regime results are arithmetic means of eight values and pooled results are arithmetic means of the 12 regime means. Both columns of inclusive upper bounds must hold, with the last column applied to **each** regime. No rounding or extra tolerance is used.

|Metric|Pooled|Per regime|
|---|---:|---:|
|Mu relative waveform error|0.333|0.385|
|Beta relative waveform error|0.471|0.533|
|Covariance change error|0.325|0.385|
|Hand probability Brier score|0.122|0.157|
|Shortlist relative waveform error|0.361|0.429|
|Tail covariance change error|0.655|0.766|

Relative waveform error is the square root of summed squared sample error divided by summed squared clean samples, over both epochs, both sides, all time points and the indicated trials and bands. Each single-band metric includes all candidates. Shortlist error uses both bands on the largest feasible balanced shortlist before validation, including folds that revert to reference only. Covariance change error is the RMS difference between reconstructed and true F over all candidates and all six coordinates. Tail error is the arithmetic mean of the ten largest per-trial RMS differences over those six coordinates. Brier score is mean squared probability error over all candidates.

Every fold must have test gain at least −0.04. Mean gain must be nonnegative across all 96 folds. Synthetic deployment is required in at least 20% of folds. Harm is allowed in at most 5% overall and at most one fold per regime. Any invalid output or failed requirement scores zero. All requirements together score one. The CPU verifier has a 600 second timeout. Keep peak total memory below 3 GiB.
