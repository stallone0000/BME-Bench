# Mobile scalp telemetry contract

This is a synthetic instrument test. It involves no patient data or diagnostic decisions. Use zero-based indices. One voltage unit represents 10 microvolts. Return values in calibrated units.

## Integration and deadline

Implement the methods below `# BEGIN EXTENSION` in `eeg/spatial.py` and `eeg/encoder.py`. Preserve the markers and preceding bytes exactly. The remaining supplied Python modules in `eeg` are fixed. Each supplied module must remain under 1 MiB. You can add Python helpers under `eeg` and import them within the extensions. Verification checks the fixed bytes and loads a separate copy of the fixed portions for scoring. Work offline with the installed packages, CPU only, at most two threads and 3 GiB total peak process RSS including verification. Verification must finish within 580 seconds of verifier main entry, including generation and scoring. The outer timeout including startup is 600 seconds. Use one process. No external data or services.

The worker imports from `/workspace` and constructs a single frozen `net = eeg.views.instrument()`. Each independent recording has P = 2 seconds at 200 Hz, T = 400 samples. One packet contains a complete L = 10 sample gate. Gates b = 0 through 39 arrive in order, starting at sample bL. **Commit the entire current gate before the next one exists.** All samples within the packet are available. No later packet can be read and earlier answers cannot be revised. Each result is copied immediately. You may retain stream state on the encoder. Index zero begins an independent recording even on replay. Only the current recording's prefix, its supplied settings and the installed code may influence a prediction.

For every gate the worker makes a fresh default `PairwiseLegendreBias` with gradients off and installs `coeff`. Calls are in this order.

1. `kernel.lead_field(xyz, poles)` returns a NumPy float64 G of shape [C,K]. Call the installed instance's forward method and use its response on each invocation. For any site array U, define F(U) as the site-to-pole block of the module's forward result on the joint U-then-poles array in original order with one leading batch dimension. Use the module's native precision. Convert the block to float64 and subtract each column's mean over C sites, then divide by its population standard deviation over C sites. These deviations are positive. G must equal F(xyz) within absolute 0.00002 per entry, including separate calibration checks with pure degrees 1, 4, 7 and 8, mixed coefficients, non-unit nonzero direction vectors and a scale of −1 in place of the default +1. The scale probe checks both forward calls and the resulting sign reversal.
2. `net.recover(record, G)` returns a tuple `(wave, clock, contact)` for this gate. Use finite NumPy float32 or float64 arrays.

All inputs including G are read-only. Leave the frozen network parameters and buffers unchanged. Do not read the evaluation machinery, redirect imports, use other recordings or rely on external state. Replaying a recording must reproduce shapes and values within absolute 0.00001 for wave and 0.000001 for probabilities. The smoke test checks a single dummy interface call.

## Packet dictionary

All entries are NumPy float64 arrays except as marked. C is the site count (10–24), K the neural mode count (4–8), N = K+2, M the differential lead count (4–8, M < C). Dimensions, xyz, poles, coeff, freq, decay, gap, mains, coupling, rails and target are fixed within one recording. Leading singleton axes denote the one available gate. The three possible wirings are observed settings. The active route is hidden. The law below is conditional on these settings.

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
| dynamics | 4 | Nominal baseline retention α, motion gain persistence η, contact retention h and clock retention k, all in (0,1) |
| leads | 1 × M × C | Signed incidence for route 0 |
| reserve | 2 × M × C | Signed incidences for routes 1 and 2, in that order |
| hint | 1 | int64 noisy route indicator in {0,1,2} |
| coupling | 3 × C | Route-specific electrode maps for residual common-mode pickup |
| mains | 1 | Line frequency, 50 or 60 Hz |
| rails | M | Positive symmetric saturation limits in lead order |
| sigma | 1 × M | Positive lead noise standard deviations |
| fault | 3 | Renewal event probability p in (0,1), artifact RMS s > 0 and persistence r in (0,1) |
| gap | 1 | int64 g with 0 < g < L |
| y | 1 × M × L | Stored voltages including padding |
| target | C × P | Boolean scoring mask for original-grid tokens |

## Acquisition law

**Rhythms.** At sample zero all mode components are independent standard normals, two per mode. For each subsequent sample each mode’s conditional mean is the previous pair rotated counterclockwise by 2π freq/200 radians and multiplied by decay for that mode. Each innovation is centered Gaussian. Its covariance is (1−decay²) times the two-dimensional identity. Evolution continues across gate boundaries. Let u at each sample be the vector of first components multiplied elementwise by the current amp row. The first K entries uN are neural. The final two uE are ocular. The desired clean voltage at that sample is X = G uN on the original grid regardless of motion.

**Motion.** The hidden two-vector w is constant over a gate. At gate zero it is standard normal with independent components. Thereafter w = η w_previous + sqrt(1−η²) ε with a fresh standard normal two-vector and the arriving gate's η. Motion can simultaneously change the cap registration, cable pickup, fault and timing settings.

**Pickup.** A single unobserved oscillator represents narrowband mains interference converted to differential voltage by electrode imbalance. It follows the same pair law as a rhythm, with frequency mains[0], decay 0.995 and unit scale. Its first component l is shared by all electrodes. The oscillator continues through route changes.

**Route.** Every candidate incidence has one +1 and one −1 per row and forms a tree on M+1 used electrodes. The first floor(M/2) rows are identical across routes and form a connected subtree. The remaining rows can use different physical sites. Trees can change every gate. The controller selects one route q per gate. At gate zero q is uniform over {0,1,2}. Thereafter the probability of changing q is 0.52 if the previous gate had a faulty contact and 0.18 otherwise. On change the two alternatives are equally likely. Tree rewiring alone does not count as a route change. Conditional on q, hint[0] equals q with probability 0.60 and each alternative with probability 0.20, with fresh randomness each gate. The active D is leads[0] for q = 0 and reserve[q−1] otherwise. The actual baseline retention β is α, α^1.18 or α^0.84 for q = 0, 1 or 2 respectively.

**Contact and burst.** Label e is a physical site used by D, or C for no fault. At gate zero or on a route change there is always a renewal. Otherwise if the previous label is C or still used by D, retain it with probability h. In all remaining cases renew.

* On renewal draw e uniformly among used sites with total probability p, else set e = C. Draw offset d independently and uniformly from 0 through g inclusive. This applies even if the redrawn label matches the old one.
* On retention keep the previous d with probability k, else draw it uniformly from 0 through g inclusive.
* For e < C, the contact voltage a over the L local samples is zero-mean Gaussian with covariance s² r^|i−j|. It starts fresh every gate, including on retention. A_i is the C-vector zero except for a_i at e. For e = C it is all zero.

**Electrode memory.** The per-electrode baseline H starts at zero once per recording. For each local sample i, in chronological order, the equations are

    V = F(cap) uN + ocular uE + drive[:,i,:] w + coupling[q,:] l + A_i
    Z[:,i] = D (V − H) + noise_i
    H_next = β H + (1−β) V

Noise entries are independent centered normals with the standard deviations sigma. H_next becomes H at the next sample, including across gates. Memory follows electrode identity through motion and rewiring. All electrodes update even during missing samples and absence from D. The mode innovations, pickup innovations, motion innovations, route and hint draws, contact and offset random draws, fresh contact processes, initial random components and noise are mutually independent except for the dependencies specified above.

**Storage.** After adding noise, clip each Z[m,i] to [−rails[m], rails[m]]. An entry at a rail represents the entire tail beyond that limit. Clipping has no effect on H. The first floor(M/2) rows store Z in order. In each remaining row, slots 0 through L−g−1 store Z at sample indices d through d+L−g−1 in order. Final g slots are zero padding without measurements. There is no wrapping.

## Outputs and scoring

* `wave` has shape [S,C,L], 1 ≤ S ≤ 32, with S fixed within each recording. Return equally weighted possible clean signals in original site and time order. Every entry must lie in [−15,15]. Each member at each time must have absolute spatial mean ≤ 0.00002 and lie in the original neural field space. Specifically the maximum absolute component of x − G G⁺ x must be ≤ 0.0002 for each scalp vector x, using the reference G and float64 NumPy default pseudoinverse.
* `clock` has shape [1,g+1] with column d giving the offset probability. `contact` has shape [1,C+1] with column e giving the label probability, including no event in column C. Both rows must sum to one within absolute 0.000001 with entries in [0,1] allowing an upper tolerance of 0.000001.
* Concatenate wave by member index over gates. Only this committed stream is scored. Neither clean X nor the true discrete labels are supplied.

For feature measurements, each member and X are evaluated separately as float32, with float32 xyz. Use `eeg.views.encode_teacher_targets` with the fixed `instrument()` in evaluation mode. Its input is the full unmodified signal in calibrated units with no extra scaling, clipping, filtering or missing-value substitution. Each site has P nonoverlapping 200-sample tokens. Token j covers [200j,200j+200), without padding. Select all true mask entries ordered by site, then token, with a false padding flag throughout. The mask only selects scoring positions. It does not remove any measurements. There are at least two selected tokens.

1. **Voltage** is the Frobenius norm of the ensemble mean minus X divided by the Frobenius norm of X, over every site and sample. These norms use float64.
2. **Latent error** is the mean absolute difference between the ensemble mean of the returned normalized features and the corresponding clean features, over selected tokens and all 48 components.
3. **Relation error** uses the selected raw patches. Apply `eeg.views.compute_logspec_view` at 200 Hz with its defaults. Each token row defines a probability distribution over all other selected tokens in this recording. Its logits are cosine similarities of these views divided by 0.1, with normalization norm floor 0.000001. Exclude self before softmax. Compare the clean probabilities q with the arithmetic mean p of the members' probabilities. Average the row Hellinger distances sqrt(0.5 × sum_j (sqrt(q_j) − sqrt(p_j))²) over the selected tokens.
4. **Power error** uses the natural log power at each selected token and each integer bin 1 through 45 Hz inclusive. Subtract the patch mean, multiply by the periodic Hann window of length 200 and use the unnormalized length-200 real FFT. Take the natural logarithm of squared magnitude floored at 0.000001. For clean value v and member values u, score mean_i |u_i−v| minus one half of mean_{i,j} |u_i−u_j| over all S² ordered pairs including self. Average over tokens and bins.
5. **Clock error** uses the returned clock row against the actual offset.
6. **Contact error** uses the returned contact row against the actual label.

For the first four axes take the arithmetic mean of the recording scores within the population being graded. For each diagnostic use the square root of the mean over all gates in that population of the sum over columns j of (predicted_j − 1[j = actual])². Feature extraction, spectral transforms and softmax use float32. Feature differences, Hellinger distances, power scores, diagnostic arithmetic and aggregation use float64. Each population has 48 independent recordings. Mobile stresses moving geometry, frontal emphasizes ocular pickup and anterior targets, sparse increases the number of absent electrodes and rewiring, and traction increases motion pickup. Population labels are withheld. In pooled scoring all 192 recordings have equal weight. Separate unscored calibration and boundary probes check hard requirements, including extreme dimensions, gaps, retention settings and two-token masks. Replay follows unrelated streams including a truncated recording. Each regime and the entire pooled population are graded independently. Reward is 1 exactly when every hard requirement holds and every unrounded score is at or below its ceiling. Otherwise reward is 0.

| Population | Voltage | Latent | Relation | Power | Clock | Contact |
|---|---:|---:|---:|---:|---:|---:|
| mobile | 0.790 | 0.476 | 0.249 | 0.814 | 0.500 | 0.695 |
| frontal | 0.926 | 0.543 | 0.239 | 0.893 | 0.640 | 0.815 |
| sparse | 0.766 | 0.480 | 0.242 | 0.801 | 0.518 | 0.643 |
| traction | 0.805 | 0.490 | 0.243 | 0.823 | 0.529 | 0.772 |
| pooled | 0.822 | 0.499 | 0.243 | 0.833 | 0.544 | 0.733 |
