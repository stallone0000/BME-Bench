# Streaming scalp receiver

## Interface and time

Complete `NormMSVectorQuantizer.forward(self, frame)` in `model/norm_ms_quantizer.py`. All edits in that file must follow the unchanged line `    # Editable streaming encoder` including its newline. You may add local helper modules. Leave the package initializer, fixed prefix and `model/standard_1020_chorder.py` unchanged. The receiver independently loads the fixed geometry and decoder. Only responses through this class count.

A Python process instantiates the class with no arguments once per recording. Each call receives one dict for the entire current second in order. On the target clock at time index t, sample j is at (200t+j)/200 seconds from recording start, j=0…199. The received columns can have a circular buffer offset as specified below. The reference is the recorder's fixed external reference. No rereferencing, inter-packet overlap, padding, warmup or delayed revisions. All sensor values and coefficients use microvolts. No phase extrapolation across packet boundaries is implied. Only current and past packets of this recording may inform the answer. Reset state between recordings. No runtime writes in the workspace, side channels, test access, files of predictions, network, subprocesses or changes to evaluation code. Reserve stdin and stdout for the caller. Deterministic CPU execution, two CPUs and a 3 GiB total working set including receiver, with 600 seconds for the complete verification. During scoring a separate receiver process gets only the current packet and must return before another is sent. The scored suite has 80 independent 24-packet recordings (20 each for drift, reseating, impulses and combined disruption), plus short interface checks. The memory gate measures the sum of evaluator peak RSS and maximum child peak RSS (≤ 3,145,728 KiB) and the time budget includes all checks.

Keep the class an instantiable torch.nn.Module. An unchanged output snapshot must remain exactly equal across later calls. Altering previously returned arrays or previous input buffers after a return may change later outputs by at most 1e-12 per entry. Output arrays must be writable snapshots, independent of caller mutations. For identical prefixes including interleaved instances, repeat runs and a fresh process, the maximum absolute difference per output may not exceed 1e-12. Reordering received rows together with their names, field and sigma must change P by at most 1e-7 and A by at most 1e-6. An input-response check adds the waveform of twice book row 2 to every received lead on one first packet. On that pair the maximum absolute change must exceed 1e-3 in P and 1e-2 µV in A. The probe checks and scoring require silent stdout. Interface probes can use partial, perturbed or noiseless signals, sigma from 0.3 to 25 µV, rotated kernels, near-Nyquist carriers, a single lead, all leads or none, even at startup. Only functional checks apply to these probes.

All indices start at zero. Floating data are finite NumPy float64 arrays. In a recording, only `book` and `kernels` are guaranteed constant. Treat other fields as current calibration or observation, with no extra information about latent values in the selection or order of channels or in calibration changes.

## Source law

The canonical order of the 90 electrodes is `standard_1020`. Read `ms_ch_dict` in increasing scale order from 0 to 4, retaining each scale's group order. Their sizes are 1, 3, 12, 36 and 90 groups. Number these nodes consecutively from 0 through 141. Each parent is the unique containing group one scale coarser. Every node has a categorical source index in 0…4. Each channel inherits the five nodes containing it.

The following fields give conditional probabilities, with each last axis strictly positive and normalized. For the first packet, all previous indices, including the pickup state, equal zero. Apply the same transition law even for that first packet.

| Field | Shape | Axes in order |
|---|---|---|
| `global_p` | (5,5) | previous root, current root |
| `zone_p` | (3,5,5,5) | zone number (node minus one), current root, previous index of this zone, current zone index |
| `local_p` | (138,5,5) | node number minus four, current parent index, current node index |
| `switch` | (3,3) | previous pickup state, current pickup state |

Draws are independent conditional on the listed inputs. Earlier patches affect the current sources only through the previous root and three zones. The pickup chain is independent of all clean sources. No true indices are supplied during streaming.

## Electrical model

* `book` (5,6) holds the common row vectors for the five source indices. `kernels` (5,6,6) contains one center-tap refinement matrix per scale, with output dimension before input dimension. For a column vector b from the book, the physical contribution at scale s is (b + kernels[s] b)/2. Off-center taps and bias are zero. The clean coefficient vector C at each electrode is the sum of its five contributions. This is the fixed decoder on one-hot tokens.
* `bank` (6,200) contains three consecutive cosine/sine pairs at distinct positive integer frequencies below Nyquist, with common phase within each pair. Rows are mutually orthogonal with squared norm 100. A coefficient row C represents the waveform C @ bank. Its three band amplitudes are the Euclidean lengths of the successive pairs, in supplied order.
* `names` is a list of M distinct canonical strings, in arbitrary arrival order (0 ≤ M ≤ 90). `eeg` (M,200), `sigma` (M,6) and `field` (3,M,6) use that same row order. An absent channel contributes no measurement. It remains in the clean model, outputs and scores.
* `aux` (3,200) gives synchronized band-filtered interference monitors in µV, including during complete lead loss. Each trace can overlap the neural rhythms and carries a varying broadband component. Monitor waveforms are measured covariates, independent of the clean tokens and pickup given the bank. Their distribution is unspecified. Expect monitor coefficient lengths around 12–24 µV and periods with very little energy outside the bank.

## Contact and interference model

For each electrode i (canonical index) and sample j on the target clock, define the analogue trace X. Use the row associated with i wherever arrays have received rows.

    X[i,j]   = ((C[i] + field[u,i] + e[i]) @ bank)[j] + g[i] @ aux[:,j]
    eeg[i,j] = a[i] X[i,(j − b[i]) mod 200] + w[i,j] + d[i,j]

Here i indexes the same physical electrode across terms, u is the single current pickup state, and the clean target excludes all interference. Errors e are independent zero-mean Gaussian coefficient errors with the supplied standard deviations sigma. Background w is independent white Gaussian sample noise with standard deviation 1.5 µV. Each sample independently has probability p of a contact impulse d drawn from a zero-mean Gaussian with standard deviation 95 µV, otherwise d is zero.

Each physical electrode has its own unobserved dimensionless three-vector g of coupling gains. At startup these are independent standard normal vectors. Every subsequent second, including during telemetry gaps, each electrode independently resets its entire vector to a fresh standard normal draw with probability h outside a disturbance interval and 1.6h inside. Otherwise it adds Gaussian drift with covariance s² I.

## Acquisition lanes

A packet has a common target clock. Missing readout headers hide both the starting slot b and the range multiplier a of several amplifier lanes. No sample crosses a packet boundary. All channels with i divisible by three have (b,a) = (0,1) throughout. Each other channel belongs to lane

    (2 floor(i / 3) + (i mod 3) − 1) mod 30

These 30 two-channel lanes each have a single (b,a) shared by all their electrodes. Settings begin at (0,1) before the first packet. At packet zero every lane redraws. On each subsequent packet each lane independently redraws with probability r outside the disturbance interval and r + 0.29 inside, otherwise retaining both settings. A redraw selects b uniformly from the integers −3 through 3 and independently selects a uniformly from {0.78, 1, 1.28}. A redraw can repeat the current settings. Settings evolve even during full or partial loss. The aux monitors and all supplied calibrations are on the target clock, with sigma specified before range multiplication. Neither w nor d is multiplied by a.

Each recording has one hidden contiguous disturbance interval [start, stop), with integer start in [3,8] and stop in [15,21]. Base parameters are constant within a recording, with h in [0.02,0.12], s in [0.03,0.07], p in [0.05,0.12] and r in [0.12,0.38]. There is no specified prior over parameters or interval locations. Conditional on these and supplied calibrations and availability, all random draws are independent except for the dependencies specified above. Regimes emphasize drift, reseating, impulses and combined disruption. The regime and disturbance times are never provided. Transitions, carrier bank and interference can change on any packet. Channel losses include isolated drops, rotating zones and bursts. No training or calibration prefix is provided.

## Output and physical checks

Return a tuple or list (P, A) of two NumPy float64 arrays with finite entries.

* P (142,5) reports the current marginal probability of each index at each node, given the data received so far. Entries must be nonnegative, at most 1 + 1e-9, and each row sum within 1e-7 of one. The receiver uses the rows as supplied, without rounding or renormalization. Its waveform estimate uses coefficient rows D from `decode` with P in place of one-hot rows, i.e. each contribution is averaged under that node's reported row.
* A (90,3) reports expected clean band amplitudes given the same data, in canonical electrode order. Each value must lie in [0,100] µV. For each electrode and band it must be at least the corresponding pair length in D and at most the sum over its five nodes of the expected pair length of that node's individual contribution under P. Both inequalities allow 1e-6 µV absolute error.

No class decision or unique optimum is required. Ties in estimates are unrestricted. All samples count, including those in the first and last packets. Any exception, invalid response or physical violation fails the run.

## Scoring

Use the following five losses for each recording. All means are uniform over the indicated pairs. All squared norms sum over the last axis. Let E = D − C and let B be the three true pair lengths of C. Half the squared coefficient norm gives mean waveform power for this bank.

* **W** is full-cap waveform RMSE in µV, the square root of the mean of ‖E‖² / 2 over all packet/electrode pairs.
* **A** is full-cap rhythm error in µV, the square root of the mean of ‖A − B‖² / 2 over the same pairs.
* **L** measures local contrast immediately upon a change of readout settings. Subtract from E its mean over the electrode's scale-2 group on that packet, coefficient by coefficient, including itself and all missing electrodes. Call this residual R. L in µV² is the mean of ‖R‖² / 2 over received packet/electrode pairs whose actual (b,a) differs from the preceding packet, including changes from (0,1) at startup. Use realized C in the entire contrast calculation.
* **I** and **F** are Brier losses. Include each packet/node pair once for local nodes 4 through 141 whose group contains at least one received electrode on that packet. The usual token is the first maximizer of local_p[node−4, true current parent token, :]. An innovation has a true token different from that usual token. I averages the squared distance between the reported probability row and the true one-hot vector on innovations. F averages it on all other included pairs. Both use realized tokens.

For W and A use realized targets except on fully absent zones (no received electrode in that scale-1 group). On each such zone average the **squared losses** over its unobserved draws before taking recording means and square roots. Keep outputs fixed. Use the true current root when any lead is received. When M = 0, also average over the current root with weights global_p[true preceding root, :]. For each root, use zone_p[zone number, root, true immediately preceding zone token, :] and the three successive local_p rows along each electrode path. The weight of each of the 625 paths below that root is the product of these four probabilities. Decode the corresponding clean path and its pair lengths for each loss. Use zero for all pre-recording indices. This averaging includes the conditional variance. Hidden draws are never sent to the receiver.

Every scored recording has nonempty subsets for all losses. Each regime averages its recording losses equally, after any square roots. The pooled losses are equal-weight means of the four regime means. Reward is 1 only if every functional, integrity, resource and physical check passes and all 25 unrounded float64 losses are at or below their respective ceilings. Otherwise reward is 0.

| Ceiling | W | L | A | I | F |
|---|---:|---:|---:|---:|---:|
| Pooled | 4.5325 | 1.1097 | 2.6905 | 0.2839 | 0.0773 |
| Drift | 4.2969 | 1.1317 | 2.6356 | 0.2862 | 0.0821 |
| Reseating | 4.3293 | 1.1133 | 2.6362 | 0.2894 | 0.0741 |
| Impulses | 4.4405 | 0.9451 | 2.5461 | 0.26 | 0.0671 |
| Combined | 5.4012 | 1.3316 | 3.1447 | 0.321 | 0.0919 |
