# Repeated-target EEG instrument

## Submission boundary

Only `inverse.py` and the extension below the marked line in `models/var_eeg.py` are submitted. Keep the prefix through that line, the rest of the model files, `calibration.py` and `instrument.npy` byte-identical. Additional helper definitions belong in the two editable regions. The verifier stages just these modules and the frozen instrument. There is no command-line entry point. Use the supplied CPU libraries, one numerical thread and deterministic computations. The complete suite has 600 seconds. Keep total memory below 3 GiB. Work in memory without network or external files. Do not modify inputs, the instrument, the harness or process globals. Temporary attention caches must be clear between calls.

## Inputs

`inverse.infer(p)` receives one dictionary per acquisition regime. A batch contains N independent target groups (1–320). Each has R=6 runs in chronological order. Each run contains J=6 flashes. D=8 aligned visual coordinates, C=12 leads, K=29 nuisance components. Indices start at zero. Arrays are NumPy float64 except where specified. Scalars are Python numbers.

|Key|Shape|Meaning|
|---|---|---|
|eeg|R,N,C,T float32|Recorded scalp potentials in microvolts|
|live|R,C bool|Usable leads. False entries have no observation and store zeros|
|isi|integer|Onset separation in samples, 20–40 inclusive|
|h|D,C,200|Calibrated response to unit coordinate activation in microvolts|
|gain|R,C|Positive dimensionless response gain|
|nuisance|R,K,C,T|Additive nuisance modes in microvolts per standard deviation|
|cov|C,C|Positive definite innovation covariance in squared microvolts|
|rho|float|Temporal noise coefficient, 0 ≤ rho < 1|
|scatter|float|Target variability, 0 < scatter < 1|
|initial|J|Run-zero target position probabilities|
|transition|R−1,J,J|Row-stochastic position transitions from run r to r+1|

All runs use 200 Hz. Sample t occurs at (t−40)/200 seconds relative to the first flash, including 200 ms of pre-stimulus recording. Flash j starts at sample 40+j·isi. The number of samples T is 240+5·isi. Each response covers offsets 0 through 199 inclusive and is zero elsewhere. There is no cyclic extension, resampling, baseline correction or truncation of the last response. Channel indices enumerate four posterior-to-anterior rows, left to right within each row. Every array uses the same lead order. The entire batch is available offline. No event after the last flash contributes.

## Phantom law

The hidden stimulus for a group has coordinates e with eight independent standard normal entries. Its signed contrast image I is defined by `calibration.screen` on float32 coordinates. Pixel [0,0] is top left, rows increase downward, columns to the right. The screen comprises 8×8 equal cells sampled at their centers. The same e applies to all runs. The target slot Z in run zero has distribution initial. Given Z in run r equals j, the probability of slot k in the next run is transition[r,j,k]. These labels are independent of e.

Each distractor drives an independent standard normal D-vector. The target drive conditional on e is Gaussian with mean sqrt(1−scatter²) times e and covariance scatter² times the identity. Its fluctuations are independent across runs. The evoked component for each flash is the sum of the D calibrated responses h weighted by that flash's drive coordinates. All overlapping contributions add. Gain multiplies only this total evoked component, separately on each lead.

The recording also contains the sum of the K supplied nuisance modes with independent standard normal coefficients. A coefficient is shared across leads and time for its mode, with a fresh draw for each group and run. These modes cover drift, offsets, ocular activity, oscillations and line pickup. Background noise is a stationary zero-mean Gaussian process. Its covariance between leads c and d at samples t and u is cov[c,d] times rho raised to |t−u| divided by (1−rho²), including the pre-stimulus samples. The zero-lag power factor is one. Noise is independent between groups and runs. All random quantities are independent except for the dependencies stated above. The summed recording is rounded to float32. Lead loss applies to the whole run after acquisition. Trial-specific draws, true drives and target positions are unavailable.

## Required outputs

Return a pair of finite NumPy float32 or float64 arrays from `infer`.

* P has shape [N,R,J]. P[n,r,j] estimates the probability of target position j in run r given the recordings. Entries must lie in [0,1+1e−7], with each row sum within 1e−6 of one.
* M has shape [N,J,D]. M[n,j] estimates e conditional on the target in **run zero** occupying j, using all runs. Absolute entries must be ≤12, including for negligible probabilities. The estimates are judged by the risks below. There is no prescribed inference procedure or discrete choice among ties.

`VAREEG.render(self, condition)` accepts a CPU float32 tensor [B,8] and returns one finite CPU float32 tensor [B,4,8,8] with absolute entries ≤10. The conditions are rows of M flattened group first, slot fastest and cast to float32, batched in order in chunks of at most 96. The instrument from `calibration.instrument()` is in evaluation mode. The same instance serves all calls.

Each map is the full 8×8 cumulative signed field for one level in `self.patch_nums` order. Values are unclipped. The instrument has a single scalar feature channel. Within a level tokens are row-major. Its legal outputs are defined by the following consistency requirements.

* The supplied masked `forward` defines the logits for the given conditions. Its context excludes the first level. The context segment for each later level is the preceding submitted cumulative map at that later resolution (PyTorch area interpolation), flattened to [B,side²,1]. Context segments concatenate in increasing level order. Each level sees itself and earlier levels only. The first position is the instrument's projected neural start. No unconditional branch, temperature adjustment, stochastic sampling or probability truncation applies.
* Each token represents the probability-weighted mean of the frozen embedding entries under the full softmax of its logits. The corresponding cumulative maps are defined by the supplied quantizer's `embed_to_fhat` with all levels at maximum size, retaining every prefix. The instrument uses PyTorch bicubic expansion with align_corners=False, edge replication, no antialiasing and identity residual transforms. There is no intermediate clipping or rounding to a code index.
* Maximum absolute discrepancy from this masked consistency check is 0.0002 over **all** entries. Each render call must execute the supplied attention backbone via the block module interface and the supplied quantizer's `get_next_autoregressive_input` or `embed_to_fhat` on the reconstruction path. These interfaces are monitored. Replacing them or emitting independent screen predictions is invalid.

## Binary grading

There are twelve regimes. Each has 320 independent groups. All protocol checks must succeed. Metrics use float64 arithmetic on the returned values with natural logarithms. Averages are uniform across the indices named below. There is no renormalization of submitted probabilities. Let H[r,j] be one at the true slot and zero elsewhere, with the group index implicit. Let w[j]=P[0,j], A be the sum over j of w[j] M[j], and V[j] the last rendered map for M[j] clipped elementwise to [−1,1]. Y is the sum over j of w[j] V[j]. Squared image errors refer to individual pixels. No registration, padding or masking is applied to images.

|Error|Definition within a regime|Pooled maximum|Each regime maximum|
|---|---|---:|---:|
|Neural coordinates|Square root of mean (A−e)² over groups and coordinates|0.660|0.705|
|Event Brier|Mean over groups and runs of the sum over j of (P[r,j]−H[r,j])²|0.385|0.459|
|Event log loss|Mean over groups and runs of −ln(max(1e−12,P[r,Z[r]]))|0.755|0.893|
|Contrast|Square root of mean (Y−I)² over groups and pixels|0.416|0.438|
|Localized contrast|Square root of mean over groups and pixels of the sum over j of (w[j] V[j]−H[0,j] I)²|0.480|0.509|
|False attribution|Square root of mean over groups, runs and pixels of Y² times the sum of P[r,j]² over incorrect slots in that run|0.187|0.204|

The pooled value is the arithmetic mean of the twelve regime values **after** any square roots. Equality passes. Any nonfinite value, interface failure, missed limit or violated invariant gives zero. Otherwise reward is one. The public smoke checks shapes on a tiny uncalibrated fixture only.
