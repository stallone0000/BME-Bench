# Mobile scalp telemetry contract

This is a synthetic instrument test. It involves no patient data or diagnostic decisions. Use zero-based indices. One voltage unit represents 10 microvolts. Return values in calibrated units.

## Integration and deadline

Implement the methods below `# BEGIN EXTENSION` in `eeg/spatial.py` and `eeg/encoder.py`. Preserve the markers and preceding bytes exactly. The remaining supplied Python modules in `eeg` are fixed. Each supplied module must remain under 1 MiB. You can add Python helpers under `eeg` and import them within the extensions. Verification checks the fixed bytes and loads a separate copy of the fixed portions for scoring. Work offline with the installed packages, CPU only, at most two threads and 3 GiB total peak process RSS including verification. The entire verification has 600 seconds. No external data or services.

The worker imports from `/workspace` and constructs a single frozen `net = eeg.views.instrument()`. Each independent recording has P = 2 seconds at 200 Hz, T = 400 samples. One packet contains a complete L = 10 sample gate. Gates b = 0 through 39 arrive in order, starting at sample bL. **Commit the entire current gate before the next one exists.** All samples within the packet are available. No later packet can be read and earlier answers cannot be revised. Each result is copied immediately. You may retain stream state on the encoder. Index zero begins an independent recording even on replay. Only the current recording's prefix, its supplied settings and the installed code may influence a prediction.

For every gate the worker makes a fresh default `PairwiseLegendreBias` with gradients off and installs `coeff`. Calls are in this order.

1. `kernel.lead_field(xyz, poles)` returns a NumPy float64 G of shape [C,K]. Use the supplied kernel response. For any site array U, define F(U) as the site-to-pole block of the module's forward result on the joint U-then-poles array in original order with one leading batch dimension. Use the module's native precision. Convert the block to float64 and subtract each column's mean over C sites, then divide by its population standard deviation over C sites. These deviations are positive. G must equal F(xyz) within absolute 0.00002 per entry, including separate calibration checks with a pure degree-eight coefficient vector.
2. `net.recover(record, G)` returns a tuple `(wave, clock, contact)` for this gate. Use finite NumPy float32 or float64 arrays.

All inputs including G are read-only. Leave the frozen network parameters and buffers unchanged. Do not read the evaluation machinery, change imports, use other recordings or rely on external state. Replaying a recording must reproduce shapes and values within absolute 0.00001 for wave and 0.000001 for probabilities. The smoke test checks a single dummy interface call.

## Packet dictionary

All entries are NumPy float64 arrays except as marked. C is the site count (10–24), K the neural mode count (4–8), N = K+2, M the differential lead count (4–8, M < C). Dimensions, xyz, poles, coeff, freq, decay, gap and target are fixed within one recording. Leading singleton axes denote the one available gate. All motion, wiring, noise and calibration inputs are observed settings. The law below is conditional on these settings.

| Key | Shape | Meaning |
|---|---|---|
| index | 1 | int64 gate number b |
| xyz | C × 3 | Original site unit directions, x right, y anterior, z superior |
| cap | C × 3 | Current registered unit directions in the same head frame, same electrode order |
| poles | K × 3 | Fixed neural pole unit directions |
| coeff | 9 | Kernel coefficients in ascending degree order |
| ocular | C × 2 | Current vertical and horizontal eye propagation maps |
| freq | N | Frequencies in Hz in (0,100) |
| decay | N | One-sample correlation magnitudes in (0,1) |
| amp | 1 × N | Positive gate-specific mode scales |
| drive | C × L × 2 | Calibrated voltage response to two observed motion components at unit gain |
| dynamics | 4 | Baseline retention α, motion gain persistence η, contact retention h and clock retention k, all in (0,1) |
| leads | 1 × M × C | Current signed incidence D |
| sigma | 1 × M | Positive lead noise standard deviations |
| fault | 3 | Renewal event probability p in (0,1), artifact RMS s > 0 and persistence r in (0,1) |
| gap | 1 | int64 g with 0 < g < L |
| y | 1 × M × L | Stored voltages including padding |
| target | C × P | Boolean scoring mask for original-grid tokens |

## Acquisition law

**Rhythms.** Each mode has an independent pair of standard normal components at sample zero. For each subsequent sample its conditional mean is the previous pair rotated counterclockwise by 2π freq/200 radians and multiplied by decay for that mode. Its innovation covariance is (1−decay²) times the two-dimensional identity. Evolution continues across gate boundaries. Let u at each sample be the vector of first components multiplied elementwise by the current amp row. The first K entries uN are neural. The final two uE are ocular. The desired clean voltage at that sample is X = G uN on the original grid regardless of motion.

**Motion.** The hidden two-vector w is constant over a gate. At gate zero it is standard normal with independent components. Thereafter w = η w_previous + sqrt(1−η²) ε with a fresh standard normal two-vector and the arriving gate's η. Motion can simultaneously change the cap registration, cable pickup, fault and timing settings.

**Contact and burst.** Every row of D has one +1 and one −1. Its edges form a tree on M+1 used electrodes. This tree can change every gate. Some sites can remain absent throughout. Label e is either a used site or C for no fault. At b = 0 there is a renewal. For b > 0, if the previous label is C or still used, retain it with probability h. Otherwise, or when the retention draw fails, there is a renewal.

* On renewal draw e uniformly among used sites with total probability p, else set e = C. Draw offset d independently and uniformly from 0 through g inclusive. This applies even if the redrawn label matches the old one.
* On retention keep the previous d with probability k, else draw it uniformly from 0 through g inclusive.
* For e < C, the contact voltage a over the L local samples is zero-mean Gaussian with covariance s² r^|i−j|. It starts fresh every gate, including on retention. A_i is the C-vector zero except for a_i at e. For e = C it is all zero.

**Electrode memory.** The per-electrode baseline H starts at zero once per recording. For each local sample i, in chronological order, the equations are

    V = F(cap) uN + ocular uE + drive[:,i,:] w + A_i
    Z[:,i] = D (V − H) + noise_i
    H_next = α H + (1−α) V

Noise entries are independent centered normals with the standard deviations sigma. H_next becomes H at the next sample, including across gates. Memory follows electrode identity through motion and rewiring. All electrodes update even during missing samples and absence from D. The mode innovations, motion innovations, contact and offset random draws, fresh contact processes, initial random components and noise are mutually independent except for the dependencies specified above.

**Storage.** The first floor(M/2) rows store Z in order. In each remaining row, slots 0 through L−g−1 store Z at sample indices d through d+L−g−1 in order. Final g slots are zero padding without measurements. There is no wrapping.

## Outputs and scoring

* `wave` has shape [S,C,L], 1 ≤ S ≤ 32, with S fixed within each recording. Return equally weighted possible clean signals in original site and time order. Every entry must lie in [−15,15]. Each member at each time must have absolute spatial mean ≤ 0.00002 and lie in the original neural field space. Specifically the maximum absolute component of x − G G⁺ x must be ≤ 0.0002 for each scalp vector x, using the reference G and float64 NumPy default pseudoinverse.
* `clock` has shape [1,g+1] with column d giving the offset probability. `contact` has shape [1,C+1] with column e giving the label probability, including no event in column C. Both rows must sum to one within absolute 0.000001 with entries in [0,1] allowing an upper tolerance of 0.000001.
* Concatenate wave by member index over gates. Only this committed stream is scored. Neither clean X nor the true discrete labels are supplied.

For feature measurements, each member and X are evaluated separately as float32, with float32 xyz. Use `eeg.views.encode_teacher_targets` with the fixed `instrument()` in evaluation mode. Its input is the full unmodified signal in calibrated units with no extra scaling, clipping, filtering or missing-value substitution. Each site has P nonoverlapping 200-sample tokens. Token j covers [200j,200j+200), without padding. Select all true mask entries ordered by site, then token, with a false padding flag throughout. The mask only selects scoring positions. It does not remove any measurements. There are at least two selected tokens.

1. **Voltage** is the Frobenius norm of the ensemble mean minus X divided by the Frobenius norm of X, over every site and sample. These norms use float64.
2. **Latent error** is the mean absolute difference between the ensemble mean of the returned normalized features and the corresponding clean features, over selected tokens and all 48 components.
3. **Relation error** uses the selected raw patches. Apply `eeg.views.compute_logspec_view` at 200 Hz with its defaults. Each token row defines a probability distribution over all other selected tokens in this recording. Its logits are cosine similarities of these views divided by 0.1, with normalization norm floor 0.000001. Exclude self before softmax. Compare the clean probabilities q with the arithmetic mean p of the members' probabilities. Average the row sums of q log(q / max(p, 1e−30)) with zero terms for q = 0.
4. **Power error** uses the natural log power at each selected token and each integer bin 1 through 45 Hz inclusive. Subtract the patch mean, multiply by the periodic Hann window of length 200 and use the unnormalized length-200 real FFT. Take the natural logarithm of squared magnitude floored at 0.000001. For clean value v and member values u, score mean_i |u_i−v| minus one half of mean_{i,j} |u_i−u_j| over all S² ordered pairs including self. Average over tokens and bins.
5. **Clock error** uses the returned clock row against the actual offset.
6. **Contact error** uses the returned contact row against the actual label.

For the first four axes take the arithmetic mean of the recording scores within the population being graded. For each diagnostic use the square root of the mean over all gates in that population of the sum over columns j of (predicted_j − 1[j = actual])². Diagnostic arithmetic and score aggregation use float64. There are 128 independent recordings in mobile and 64 each in frontal, sparse and traction. In pooled scoring, all 320 recordings have equal weight. Each regime and the entire pooled population are graded independently. Reward is 1 exactly when every hard requirement holds and every unrounded score is at or below its ceiling. Otherwise reward is 0.

| Population | Voltage | Latent | Relation | Power | Clock | Contact |
|---|---:|---:|---:|---:|---:|---:|
| mobile | 0.515 | 0.337 | 0.191 | 0.882 | 0.429 | 0.704 |
| frontal | 0.649 | 0.415 | 0.201 | 1.003 | 0.497 | 0.763 |
| sparse | 0.559 | 0.371 | 0.222 | 0.929 | 0.456 | 0.628 |
| traction | 0.529 | 0.343 | 0.192 | 0.900 | 0.392 | 0.737 |
| pooled | 0.539 | 0.354 | 0.195 | 0.898 | 0.440 | 0.691 |
