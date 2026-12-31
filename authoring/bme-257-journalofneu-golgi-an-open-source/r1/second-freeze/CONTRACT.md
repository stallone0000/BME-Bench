# Cuff calibration with intermittent unit tracking

## Scope

This is an offline inverse problem on simulated peripheral nerve preparations. Each preparation contains a curved fiber population in a four-row cuff. Several short recording sessions (epochs) share the same fibers. Each epoch has a different effective contact field. The observations are incomplete, noisy threshold sweeps. Estimate one physically admissible model per preparation that transfers to withheld waveforms. This reduced initiation model does not simulate propagating spikes or prescribe treatment.

## Code contract

Keep `pipeline.py`, `smoke.py` and the original bytes before the first `def calibrate(` in `steering.py` and `def excitability(` in `selectivity.py` unchanged. Implement the two functions from those lines onward. Keep their names, argument order and returns. Helpers and additional local modules are allowed. Use the provided CPU environment and deterministic computation. Read only the study and your own implementation, leave inputs and fixed functions unchanged, and do not access grading files or other preparations. All functions run offline. Each study is independent even when batched in the same process.

* `steering.calibrate(bank, offsets, study)` returns `(mix, gain, state)`. The first two objects define the field used to compute `peak`. State is arbitrary in-memory information passed on within this call to the pipeline.
* `selectivity.excitability(peak, study, state)` returns `(rho, tau)`. Peak is the positive drive per unit stimulus for calibration sweeps, shaped (E,F,M). Both returned arrays apply across all epochs.
* The fixed runner packages the four estimates as float64 NumPy arrays in an uncompressed NPZ (at most 65536 bytes). It handles all file I/O. Each value must be finite, real and within the inclusive bounds below. No extra leading or trailing dimensions. Normalizations apply independently to every epoch. Return parameters in the original anatomical and contact order, regardless of recording labels.

| Estimate | Shape | Interpretation | Hard constraints |
|---|---|---|---|
| mix | E,4 | effective fraction of each field bank | [0,1], absolute row sum error from 1 at most 1e-7 |
| gain | E,20 | dimensionless transfer efficiency of each contact | [0.2,3.5], absolute row mean error from 1 at most 1e-7 |
| rho | F, | long-pulse drive threshold, mV/mm² | [0.5,180] |
| tau | F, | pulse width giving twice long-pulse threshold, µs | [15,1200] |

## Study dictionary

All indices start at zero. Inputs are float64 except for int64 lengths and labels. Scored sizes are E=3 epochs, F=72 fibers, M=96 calibration sweeps per epoch and N=sum(lengths) points. Each scored path has 83 vertices. The public fixture uses E=1, F=4, M=8 and 19 vertices per path, one pool and only the verified block. The numerical values are arbitrary. The interface, bounds and normalization rules still apply.

| Key | Shape | Definition |
|---|---|---|
| xyz | N,3 | concatenated proximal-to-distal vertices, right-handed Cartesian x,y,z in mm. Origin at array center, +z distal |
| lengths | F, | consecutive point counts, no separator, shared by all fields |
| ve | N,80 | extracellular lead potential in mV per mA at each point for positive unit current to a distant return. Column 20b+c belongs to bank b and contact c |
| branch | F, | destination, 1 for target or 0 for trunk, both present |
| diameter | F, | fiber diameter in µm, 2.5 to 15 |
| pattern | E,M,20 | signed dimensionless current fractions during the first phase |
| width | E,M | duration in µs of each of two equal phases, 48 to 620 in calibration |
| pool | F, | int64 template pool of each anatomical fiber, labels 0 through 11 with six members each in scored studies |
| measured | E,F,M | positive threshold in mA indexed by recording slot, with NaN for missing entries |
| monitor | E,M/2 | signed natural-log ratio from the current monitor for each consecutive disjoint pair of sweeps, NaN if unavailable |

Contact 5r+j lies in axial row r (increasing z) and angular column j (increasing from +x toward +y, cyclic pitch 72 degrees). The banks represent different displacements of this array, with matched contact IDs. Supplied fields already include tissue and geometry effects. Paths need no registration. Arc length starts at zero on each fiber, accumulating Euclidean distances between successive points. The branches denote distal destinations even for fibers that are close together under the cuff.

Each sweep is an isolated symmetric rectangular biphasic pulse at rest. A positive fraction sources current in the first phase and a negative fraction sinks it. The positive fractions sum to one, the negative ones to minus one. The second phase reverses all signs with no gap. The amplitude is total sourced current per phase. Gains describe coupling to the local field, not changes to commanded current. No physiological carryover occurs between stimuli. Recording errors can persist across sweeps. Epoch order carries no time spacing. All calibration data are available jointly. No causal window or interpolation between epochs is defined.

## Forward behavior

The fixed functions define the scoring operator. They do not estimate any of the four unknowns. For clarity, the following conventions apply to all measurements and predictions.

* `load_af` processes columns independently within a path. Potential is tapered with the supplied cosine window over the outer fifth at each end, then Gaussian-smoothed along point index (standard deviation 1.2 samples, SciPy default truncation 4, nearest extension). Two successive NumPy gradients use the full path arc-length coordinate in mm and first-order endpoint differences. No derivative crosses a fiber boundary. Only vertices from 20% through 80% of total path length, both endpoints included, are eligible for initiation.
* The resulting `bank` has shape (P,4,20) in mV/(mA mm²), P retained vertices in original order. Integer `offsets` of length F+1 delimit half-open ranges [offsets[f], offsets[f+1]). There is no padding. For any retained vertex, the epoch's effective contact column is its mix-weighted sum across banks multiplied by that contact's gain. The signed local drive is the dot product of those 20 columns with the pattern. Drive D is the largest absolute local drive on the fiber across eligible vertices, floored at 1e-6. Either pulse phase may excite. Equal maxima give the same observable, with no location output.
* The clean threshold T in mA satisfies D T = rho (1 + tau / width). Activation at amplitude A is T ≤ A, including all ties. The forward operator is exact for these phantoms. Diameters carry population information, with smaller fibers generally harder to excite. Individual parameters vary even at equal diameter.

## Recording model

The anatomical fiber index f is stable. Only the second axis of `measured` uses recording slots. Each epoch consists of four consecutive blocks of 24 sweeps. For slot i, the true fiber is f = π[e,b](i), with b = floor(j/24) for sweep j. Each π is a bijection within each template pool. In block zero the mapping is the identity in **every** epoch. Later blocks may retain or reassign slots. Neither the destinations nor the spatial ordering of the fibers restrict a permutation. Pools represent similar apparent conduction speeds. No refresh flags or mappings are provided. Missing readings travel with the track.

For available readings, suppressing e in subscripts,

    ln(measured[i,j]) = ln(T[f,j]) + a[j] + h[f] z[j] + ε[f,j] + q[f,j].

* The sweep error a is the log ratio of nominal to delivered current. It is common to all fibers, typically a few tenths, with drift and occasional heavy tails. Its sum over all M sweeps in each epoch is zero before masking.
* A differential recording artifact has one waveform z per epoch and an unknown signed sensitivity h per anatomical fiber in that epoch. Both may change completely between epochs. The sums of h over fibers and z over sweeps are zero before masking. The product typically has RMS of order 0.1–0.2 log units. It can shift between blocks and correlate with pulse width. It affects the recorded threshold only.
* Ordinary reading error ε is independent centered scatter of a few hundredths in log units. The intermittent error q is zero for most readings. Missed or misattributed spikes can shift a reading several tenths to about one log unit, often in a preferred direction for that fiber, sometimes in bursts. Individual observations and entire fiber-epoch tracks can be missing.
* `monitor[e,k]` measures a[2k+1] − a[2k] plus independent centered noise with standard deviation 0.012 in log units. A minority of readbacks have an additional signed fault of order one to several tenths. This differential channel does not observe h z or spike errors.

The exact noise laws, drift, dropout, refresh frequencies, geometry and contact coupling vary across preparations and regimes. No nuisance quantities are scored. The clean test responses include none of the recording or delivery errors.

## Evaluation

There are six hidden regimes with sixteen independently generated preparations each. In every epoch of each preparation the verifier applies 48 independent test sweeps drawn from balanced bipolar, guarded and distributed patterns with phase widths in [35,920] µs. Repeated patterns are allowed. Test sweeps use the same underlying fields and fiber parameters as the calibration data. Metrics compare predictions with clean, noiseless phantom responses, with no sweep offsets. No measurements from test sweeps are supplied.

For each preparation, use all epochs, fibers and test sweeps with equal weight. A hat denotes a prediction. For Curve use all 17 amplitudes A[k] = 0.025 × 2^(k/2) mA, k=0,…,16 (implemented by `np.geomspace(.025,6.4,17)`). For this grid compute activation with the original thresholds before clipping. For Threshold, Miss and False write x = ln(clip(T,0.025,6.4)) and x̂ analogously. Miss and False integrate over a continuous log-uniform current ramp on this same interval.

1. **Drive** is sqrt(sum((D̂−D)²) / sum(D²)).
2. **Threshold** is sqrt(mean((x̂−x)²)).
3. **Miss** is the fraction of true active ramp length predicted silent, sum(max(x̂−x,0)) / sum(ln(6.4)−x).
4. **False** is the fraction of true silent ramp length predicted active, sum(max(x−x̂,0)) / sum(x−ln(0.025)).
5. **Curve** uses branch fraction R[b] active among fibers in branch b for each epoch, test sweep and amplitude. S = (R[1]−R[0])/(R[1]+R[0]), defined as zero at zero denominator, separately for truth and prediction. Score sqrt(0.5 mean((R̂−R)²) + 0.5 mean((Ŝ−S)²)). The first mean includes both branches and every point. The second includes only points where true R[0]+R[1] ≥ 0.4. All scored preparations have both activation classes and a nonempty selectivity mask.

Take the arithmetic mean of each preparation score within each regime. The pooled score for each metric is the arithmetic mean of its six regime means. For Drive, Threshold and Curve the worst score is the largest regime mean. For activation, check two operating priorities in each regime. Given its mean Miss m and mean False f, the miss-priority loss is (2m+f)/3 and the false-priority loss is (m+2f)/3. The worst scores are the maxima of the respective losses over regimes. Both ceilings apply to every regime. Pooled Miss and False are evaluated separately without priority weights. All ten unrounded values must be at or below the limits.

| Component | Pooled limit | Worst regime limit |
|---|---:|---:|
| Drive | 0.00340 | 0.00389 |
| Threshold | 0.00727 | 0.00846 |
| Miss | 0.00127 | 0.00131 (miss priority) |
| False | 0.000775 | 0.00110 (false priority) |
| Curve | 0.00918 | 0.00967 |

## Execution and acceptance

Reward is binary. Each required function must be callable with its three stated positional arguments. The verifier checks the fixed files and prefixes byte for byte and runs the public fixture plus two full-size interface probes. One probe includes extra missing tracks and a sweep with at least 40 missing slots. Running the first probe again after the second must preserve each returned value within 1e-9 absolute error. Both stages must execute without modifying study arrays, bank, offsets or peak. The probes require valid outputs without accuracy scoring.

The full verifier has 600 seconds on two CPU cores, including a maximum of 120 seconds for the probe subprocess and 480 seconds for one batch of 96 studies through the fixed runner. Peak child RSS must be at most 3 GiB (3,145,728 KiB). Resource limits are hard gates. Any failed execution, invalid return, contract violation or exceeded ceiling earns zero. Passing all gates earns one.
