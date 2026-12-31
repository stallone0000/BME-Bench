# Array and population calibration

## Scope

This is an offline inverse problem on simulated peripheral nerve preparations. Each preparation contains a curved fiber population in a four-row cuff. Several short recording sessions (epochs) share the same fibers. Each epoch has a different effective contact field. The observations are incomplete, noisy threshold sweeps. Estimate one physically admissible model per preparation that transfers to withheld waveforms. This reduced initiation model does not simulate propagating spikes or prescribe treatment.

## Code contract

Keep `pipeline.py` and the original bytes before the first `def calibrate(` in `steering.py` and `def excitability(` in `selectivity.py` unchanged. Implement the two functions from those lines onward. Keep their names, argument order and returns. Helpers and additional local modules are allowed. Use the provided CPU environment and deterministic computation. Read only the study and your own implementation, leave inputs and fixed functions unchanged, and do not access grading files or other preparations. All functions run offline. Each study is independent even when batched in the same process.

* `steering.calibrate(bank, offsets, study)` returns `(mix, gain, state)`. The first two objects define the field used to compute `peak`. State is arbitrary in-memory information passed on within this call to the pipeline.
* `selectivity.excitability(peak, study, state)` returns `(rho, tau)`. Peak is the positive drive per unit stimulus for calibration sweeps, shaped (E,F,M). Both returned arrays apply across all epochs.
* The fixed runner packages the four estimates as float64 NumPy arrays in an uncompressed NPZ (at most 65536 bytes). It handles all file I/O. Each value must be finite, real and within the inclusive bounds below. No extra leading or trailing dimensions. Normalizations apply independently to every epoch. All elements follow input order.

| Estimate | Shape | Interpretation | Hard constraints |
|---|---|---|---|
| mix | E,4 | effective fraction of each field bank | [0,1], absolute row sum error from 1 at most 1e-7 |
| gain | E,20 | dimensionless transfer efficiency of each contact | [0.2,3.5], absolute row mean error from 1 at most 1e-7 |
| rho | F, | long-pulse drive threshold, mV/mm² | [0.5,180] |
| tau | F, | pulse width giving twice long-pulse threshold, µs | [15,1200] |

## Study dictionary

All indices start at zero. Inputs are float64 except for int64 lengths and labels. Scored sizes are E=3 epochs, F=72 fibers, M=96 calibration sweeps per epoch and N=sum(lengths) points. Each scored path has 83 vertices. The single smoke study uses smaller dimensions and arbitrary values for shape testing. It need not represent a consistent preparation.

| Key | Shape | Definition |
|---|---|---|
| xyz | N,3 | concatenated proximal-to-distal vertices, right-handed Cartesian x,y,z in mm. Origin at array center, +z distal |
| lengths | F, | consecutive point counts, no separator, shared by all fields |
| ve | N,80 | extracellular lead potential in mV per mA at each point for positive unit current to a distant return. Column 20b+c belongs to bank b and contact c |
| branch | F, | destination, 1 for target or 0 for trunk, both present |
| diameter | F, | fiber diameter in µm, 2.5 to 15 |
| pattern | E,M,20 | signed dimensionless current fractions during the first phase |
| width | E,M | duration in µs of each of two equal phases, 48 to 620 in calibration |
| measured | E,F,M | observed positive threshold in mA for that sweep and fiber. NaN means unavailable |

Contact 5r+j lies in axial row r (increasing z) and angular column j (increasing from +x toward +y, cyclic pitch 72 degrees). The banks represent different displacements of this array, with matched contact IDs. Supplied fields already include tissue and geometry effects. Paths need no registration. Arc length starts at zero on each fiber, accumulating Euclidean distances between successive points. The branches denote distal destinations even for fibers that are close together under the cuff.

Each sweep is an isolated symmetric rectangular biphasic pulse at rest. A positive fraction sources current in the first phase and a negative fraction sinks it. The positive fractions sum to one, the negative ones to minus one. The second phase reverses all signs with no gap. The amplitude is total sourced current per phase. Gains describe coupling to the local field, not changes to commanded current. Each sweep is independent of previous stimuli. Epoch order carries no time spacing. All calibration data are available jointly. No causal window or interpolation between epochs is defined.

## Forward behavior

The fixed functions define the scoring operator. They do not estimate any of the four unknowns. For clarity, the following conventions apply to all measurements and predictions.

* `load_af` processes columns independently within a path. Potential is tapered with the supplied cosine window over the outer fifth at each end, then Gaussian-smoothed along point index (standard deviation 1.2 samples, SciPy default truncation 4, nearest extension). Two successive NumPy gradients use the full path arc-length coordinate in mm and first-order endpoint differences. No derivative crosses a fiber boundary. Only vertices from 20% through 80% of total path length, both endpoints included, are eligible for initiation.
* The resulting `bank` has shape (P,4,20) in mV/(mA mm²), P retained vertices in original order. Integer `offsets` of length F+1 delimit half-open ranges [offsets[f], offsets[f+1]). There is no padding. For any retained vertex, the epoch's effective contact column is its mix-weighted sum across banks multiplied by that contact's gain. The signed local drive is the dot product of those 20 columns with the pattern. Drive D is the largest absolute local drive on the fiber across eligible vertices, floored at 1e-6. Either pulse phase may excite. Equal maxima give the same observable, with no location output.
* The clean threshold T in mA satisfies D T = rho (1 + tau / width). Activation at amplitude A is T ≤ A, including all ties. The forward operator is exact for these phantoms. Diameters carry population information, with smaller fibers generally harder to excite. Individual parameters vary even at equal diameter.
* Observations are multiplicatively distorted. In natural logs, the clean log threshold has an additive sweep offset common to all its measured fibers, independent reading scatter, and intermittent errors from missing the first spike or picking up another fiber. Offsets sum to zero across the M sweeps of each epoch before masking. Typical sweep variation is of order tenths of a log unit, ordinary reading scatter a few hundredths. Spike errors can be several tenths and preferentially shift a given fiber in one direction. Most available readings are ordinary. Missingness includes individual readings and occasional whole fiber-epoch gaps. Offset, noise, missingness, anatomy, coupling and spike error distributions vary. No nuisance values are supplied or required as outputs.

## Evaluation

There are 12 hidden regimes with twelve independently generated preparations each. In every epoch of each preparation the verifier applies 48 independent test sweeps drawn from balanced bipolar, guarded and distributed patterns with phase widths in [35,920] µs. Repeated patterns are allowed. Test sweeps use the same underlying fields and fiber parameters as the calibration data. Metrics compare predictions with clean, noiseless phantom responses, with no sweep offsets. No measurements from test sweeps are supplied.

For each preparation, use all epochs, fibers and test sweeps with equal weight. A hat denotes a prediction. For activation quantities also include all 17 amplitudes A[k] = 0.025 × 2^(k/2) mA, k=0,…,16 (implemented by `np.geomspace(.025,6.4,17)`). Compute activation with the original thresholds before clipping.

1. **Drive** is sqrt(sum((D̂−D)²) / sum(D²)).
2. **Threshold** is sqrt(mean(ln(clip(T̂)/clip(T))²)), with each threshold clipped to [0.025,6.4] mA.
3. **Miss** is the count of truly active but predicted silent events divided by the count of all truly active events.
4. **False** is the count of truly silent but predicted active events divided by the count of all truly silent events.
5. **Curve** uses branch fraction R[b] active among fibers in branch b for each epoch, test sweep and amplitude. S = (R[1]−R[0])/(R[1]+R[0]), defined as zero at zero denominator, separately for truth and prediction. Score sqrt(0.5 mean((R̂−R)²) + 0.5 mean((Ŝ−S)²)). The first mean includes both branches and every point. The second includes only points where true R[0]+R[1] ≥ 0.4. All scored preparations have both activation classes and a nonempty selectivity mask.

Take the arithmetic mean of each preparation score within each regime. The pooled score is the arithmetic mean of the 12 regime scores. The regime checks for drive, threshold and curve take the largest regime score for each. For activation, keep separate pooled miss and false limits and check two operating priorities in **every** regime. With m and f the regime means of Miss and False, define miss-priority risk as (2m+f)/3 and false-priority risk as (m+2f)/3. Each rate therefore has its own ceiling even if the other is zero. Take maxima separately across regimes. All ten unrounded values must be at or below their limits.

| Component | Pooled limit | Worst regime limit |
|---|---:|---:|
| Drive | 0.00360 | 0.00430 |
| Threshold | 0.01110 | 0.01350 |
| Miss | 0.00193 | 0.00219 (miss-priority risk) |
| False | 0.00120 | 0.00179 (false-priority risk) |
| Curve | 0.01125 | 0.01315 |

Reward is binary. All models must obey the bounds, normalizations and code contract. Invalid results, failure to execute either stage or any exceeded limit earn zero. The full verifier has 600 seconds on two CPU cores. Keep total working memory below 3 GiB. Neither timing nor storage is a continuous score.
