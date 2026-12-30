# Split-bank scalp EEG contract

This is a synthetic offline instrument test. No patient inference or diagnostic decision is involved. All indices start at zero. All recordings are independent. You have the complete recording when called, with no streaming or causality restriction.

## Integration

In `eeg/spatial.py` and `eeg/encoder.py` implement the methods below their respective `# BEGIN EXTENSION` lines. Preserve both marker lines and everything above them byte for byte. All other supplied Python modules in `eeg` are fixed. The verifier checks the fixed bytes and uses an independent import of those fixed portions to measure the outputs. You may add ordinary Python helper modules in `eeg` and import them within the extensions. Each supplied module must remain under 1 MiB. Run on CPU using the installed Python 3 packages, two threads and at most 3 GiB total memory including verification. There are 600 seconds for the whole verification. No network, training files or external state are needed.

A persistent Python worker uses `/workspace` on the import path, with read access to your package. It constructs the frozen `eeg.views.instrument()` once. For each recording it constructs a new default spatial bias object, disables its gradients and sets its coefficient vector to the supplied calibration. It makes two calls in order.

1. `kernel.lead_field(xyz, poles)` in the spatial module. Return a NumPy float64 array G of shape [C,K]. Use the supplied kernel's response. The reference is the sensor-to-pole block of its forward output for one joint sensor-then-pole array, with original order and a leading batch dimension. For each column subtract its mean over all C sensors and divide by its population standard deviation over those sensors. The forward response uses the module's native precision, followed by float64 standardization. Each entry must match within absolute 0.00002. All column variances are positive.
2. `net.recover(record, G)` in the encoder module. Return a triple `(wave, clock, contact)` of finite NumPy float32 or float64 arrays, described below. The verifier snapshots G before this call.

Treat all inputs as read-only. Produce deterministic results using only this recording and the shipped modules. Do not inspect the evaluation machinery, read other recordings, replace imports or change the frozen probe. Only the returned arrays count. The smoke check exercises shapes and types on a small dummy input.

## Recording and clocks

`record` is a dictionary of NumPy arrays. Entries are float64 unless otherwise stated. Dimensions vary. C is the number of scalp sites, K the number of neural modes, N = K + 2, M the number of differential leads, B the number of acquisition gates and L the samples per gate. T = BL = 200P for P whole seconds. The domain includes 10–32 sites, 4–12 neural modes, 4–12 leads (M < C), 10–25 samples per gate, and 1–6 seconds. All tuning and physical parameters needed for a record are supplied. Fixed dimensions across calls must not be assumed.

| Key | Shape | Meaning |
|---|---|---|
| xyz | C × 3 | Scalp directions from the head center, unit radius, x right, y anterior, z superior |
| poles | K × 3 | Mode directions in the same frame |
| coeff | 9 | Kernel calibration in ascending order, already installed in the spatial object |
| ocular | C × 2 | Vertical and horizontal eye propagation maps, in that order |
| freq | N | Mode frequencies in Hz, strictly between 0 and 100 |
| decay | N | One-sample correlation magnitudes in (0,1) |
| amp | B × N | Positive gate-specific mode RMS amplitudes in calibrated voltage units |
| leads | B × M × C | Signed electrode incidence in each gate |
| sigma | B × M | Positive RMS lead noise in voltage units |
| fault | 3 | Event probability p, event RMS s in voltage units, one-sample persistence r |
| gap | 1 | int64 g, 0 < g < L |
| y | B × M × L | Recorded bipolar voltages, including trailing storage padding |
| target | C × P | Boolean mask of target tokens for the feature and spectrum metrics |

Voltage unit 1 represents the nominal clean spatial RMS (10 microvolts). Do not convert outputs to microvolts. Gate b covers global sample numbers bL through (b+1)L−1, with sample zero at time zero and interval 1/200 second. Leads 0 through floor(M/2)−1 record all L samples in order. The remaining leads share one unknown integer offset d per gate, independent and uniform on 0 through g inclusive. For these leads, stored positions 0 through L−g−1 correspond to local sample numbers d through d+L−g−1 in order. The final g slots are zero padding without measurements. No time wraps across a gate. All leads use the incidence and parameters of that gate.

## Phantom law

The N modes are independent stationary Gaussian processes. Each has two components with independent standard normal initial values at sample zero. From one sample to the next the conditional mean is the previous pair rotated counterclockwise by 2π freq/200 radians and scaled by decay. The conditional covariance is (1−decay²) times the two-dimensional identity. Innovations are independent. Modes continue through all gate and second boundaries, even if the gain or wiring changes.

The contribution of a mode is its first component times its current amplitude times its spatial column. The first K columns are G, in pole order. Their sum is the clean common-average scalp signal X. The last two columns are the ocular maps. These two contributions enter the acquired voltage only. Gains apply to the output, without changing the mode dynamics.

Each incidence row has a single +1 and a single −1. The M rows form a tree over M+1 used electrodes in the gate. Wiring can change and electrodes can be absent throughout a recording. Independently in each gate, with probability p in (0,1), one uniformly chosen used electrode has an additive contact artifact. Otherwise none does. The artifact is zero-mean Gaussian over the L local samples with covariance at i,j equal to s² r^|i−j|, s positive and 0 < r < 1. It starts afresh in each affected gate. Add it at that electrode before forming the signed differences, so all incident leads see the same artifact with the appropriate signs. Independent zero-mean Gaussian noise with the supplied standard deviation is added to each differential sample. Offset draws, contact choices, event processes, modes and sensor noises are mutually independent conditional on the supplied settings.

## Output requirements

* `wave` has shape [S,C,T] with 1 ≤ S ≤ 32. Each member is a possible clean X in original site and chronological order. The ensemble has uniform weights. Every value must lie in [−15,15]. The absolute spatial mean across all C sites at each time in each member must be ≤ 0.00002.
* `clock` has shape [B,g+1]. Column d is the predicted probability that the short burst starts at local sample d.
* `contact` has shape [B,C+1]. Columns 0 through C−1 are faulty-electrode probabilities by original site. Column C is the probability of no event.
* Both probability arrays must have entries in [0,1] (upper tolerance 0.000001) and each row must sum to one within absolute 0.000001. Report full distributions. There are no ranking or tie rules.

## Measurement

The clean X, true offsets and contact labels are withheld. Every recording contributes equally. For the first four metrics take the arithmetic mean of the per-recording scores. For the two diagnostic distributions, use logarithmic loss across the suite to penalize confident errors and a bounded probability error for each regime to limit the influence of individual outliers. There are 12 regimes with 10 recordings each. Every pooled value and every regime value must be at or below its respective limit. All hard requirements must hold on every call. Reward is binary.

For feature measurements, each member and X are evaluated separately as float32, with float32 xyz. Use `eeg.views.encode_teacher_targets` with the fixed `instrument()` in evaluation mode. Its input is the full unmodified signal in calibrated units with no extra scaling, clipping, filtering or missing-value substitution. Each site has P nonoverlapping 200-sample tokens. Token j covers [200j,200j+200), without padding. Select all true mask entries ordered by site, then token, with a false padding flag throughout. The mask only selects scoring positions. It does not remove any measurements. There are at least two selected tokens.

1. **Voltage** is the Frobenius norm of the ensemble mean minus X divided by the Frobenius norm of X, over every site and sample. These norms use float64.
2. **Latent error** is the mean absolute difference between the ensemble mean of the returned normalized features and the corresponding clean features, over selected tokens and all 48 components.
3. **Relation error** uses the selected raw patches. Apply `eeg.views.compute_logspec_view` at 200 Hz with its defaults. Each token row defines a probability distribution over all other selected tokens in this recording. Its logits are cosine similarities of these views divided by 0.1, with normalization norm floor 0.000001. Exclude self before softmax. Compare the clean probabilities q with the arithmetic mean p of the members' probabilities. Average the row sums of q log(q / max(p, 1e−30)) with zero terms for q = 0.
4. **Power error** uses the natural log power at each selected token and each integer bin 1 through 45 Hz inclusive. Subtract the patch mean, multiply by the periodic Hann window of length 200 and use the unnormalized length-200 real FFT. Take the natural logarithm of squared magnitude floored at 0.000001. For clean value v and member values u, score mean_i |u_i−v| minus one half of mean_{i,j} |u_i−u_j| over all S² ordered pairs including self. Average over tokens and bins.
5. **Clock error** scores each gate against its true offset column.
6. **Contact error** scores each gate against the true electrode column or the final no-event column.

For either diagnostic, let p be the predicted row and k the correct column. The pooled score is the mean of −log(max(1e−12, min(1, p[k]))) over gates, then recordings. The regime score is the square root of the mean over that regime's recordings and gates of the sum over columns j of (p[j] − 1[j=k])². Natural logs throughout. Diagnostic calculations use float64.

| Metric | Pooled ceiling | Each regime ceiling |
|---|---:|---:|
| Voltage | 0.500 | 0.610 |
| Latent error | 0.335 | 0.412 |
| Relation error | 0.246 | 0.296 |
| Power error | 0.700 | 0.761 |
| Clock error | 0.202 | 0.510 |
| Contact error | 0.700 | 0.822 |
