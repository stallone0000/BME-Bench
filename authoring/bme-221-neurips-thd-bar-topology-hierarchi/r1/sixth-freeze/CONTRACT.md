# Streaming scalp receiver

## Interface and time

Complete `NormMSVectorQuantizer.forward(self, frame)` in `model/norm_ms_quantizer.py`. All edits in that file must follow the unchanged line `    # Editable streaming encoder` including its newline. You may add local helper modules. Leave the package initializer, fixed prefix and `model/standard_1020_chorder.py` unchanged. The receiver independently loads the fixed geometry and decoder. Only responses through this class count.

A Python process instantiates the class with no arguments once per recording. Each call receives one dict for the entire current second in order. At time index t, sample j is at (200t+j)/200 seconds from recording start, j=0…199. The reference is the recorder's fixed external reference. No rereferencing, inter-packet overlap, padding, warmup or delayed revisions. All sensor values and coefficients use microvolts. No phase extrapolation across packet boundaries is implied. Only current and past packets of this recording may inform the answer. Reset state between recordings. No side channels, test access, files of predictions, network, subprocesses or changes to evaluation code. Reserve stdin and stdout for the caller. Deterministic CPU execution, two CPUs and a 3 GiB total working set including receiver, with 600 seconds for the complete verification. During scoring a separate receiver process gets only the current packet and must return before another is sent. The scored suite has 60 independent 24-packet recordings (12 each for drift, reseating and impulses, 24 for the more variable combined regime), plus short interface checks. The memory gate measures the sum of evaluator peak RSS and maximum child peak RSS (≤ 3,145,728 KiB) and the time budget includes all checks.

Keep the class an instantiable torch.nn.Module. Output arrays must be writable snapshots, independent of caller mutations. For identical prefixes including interleaved instances, repeat runs and a fresh process, the maximum absolute difference per output may not exceed 1e-12. Reordering received rows together with their names, field and sigma must change P by at most 1e-7 and A by at most 1e-6. An input-response check adds the waveform of twice book row 2 to every received lead on one first packet. On that pair the maximum absolute change must exceed 1e-3 in P and 1e-2 µV in A. The probe checks and scoring require silent stdout. Interface probes can use partial, perturbed or noiseless signals, sigma from 0.3 to 25 µV, rotated kernels, near-Nyquist carriers, a single lead, all leads or none, even at startup. Only functional checks apply to these probes.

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

For each received electrode i and sample j the data follow

    eeg[i,j] = ((C[i] + field[u,i] + e[i]) @ bank)[j]
               + g[i] @ aux[:,j] + w[i,j] + d[i,j]

Here i indexes the same physical electrode across terms, u is the single current pickup state, and the clean target excludes all interference. Errors e are independent zero-mean Gaussian coefficient errors with the supplied standard deviations sigma. Background w is independent white Gaussian sample noise with standard deviation 1.5 µV. Each sample independently has probability p of a contact impulse d drawn from a zero-mean Gaussian with standard deviation 95 µV, otherwise d is zero.

Each physical electrode has its own unobserved dimensionless three-vector g of coupling gains. At startup these are independent standard normal vectors. Every subsequent second, including during telemetry gaps, each electrode independently resets its entire vector to a fresh standard normal draw with probability h. Otherwise it adds Gaussian drift with covariance s² I. All latent draws and measurement noises are independent except for the stated dependencies. Regime parameters are fixed within a recording, unknown to the receiver and never supplied as labels. Across workloads h ranges from 0.02 to 0.12, s from 0.03 to 0.07 and p from 0.05 to 0.12. These are bounds, with no specified prior over regimes. The regimes stress drift, reseating, impulsive contamination and combined disruption. Transitions, carrier bank and interference can change on any packet. Channel losses include isolated drops, rotating zones and bursts. No training or calibration prefix is provided.

## Output and physical checks

Return a tuple or list (P, A) of two NumPy float64 arrays with finite entries.

* P (142,5) reports the current marginal probability of each index at each node, given the data received so far. Entries must be nonnegative, at most 1 + 1e-9, and each row sum within 1e-7 of one. The receiver uses the rows as supplied, without rounding or renormalization. Its waveform estimate uses coefficient rows D from `decode` with P in place of one-hot rows, i.e. each contribution is averaged under that node's reported row.
* A (90,3) reports expected clean band amplitudes given the same data, in canonical electrode order. Each value must lie in [0,100] µV. For each electrode and band it must be at least the corresponding pair length in D and at most the sum over its five nodes of the expected pair length of that node's individual contribution under P. Both inequalities allow 1e-6 µV absolute error.

No class decision or unique optimum is required. Ties in estimates are unrestricted. All samples count, including those in the first and last packets. Any exception, invalid response or physical violation fails the run.

## Scoring

For one recording let E = D − C. Let R be E minus its within-group mean at scale 2, computed separately for every frame and coefficient over all electrodes in the electrode's group (including itself). Let B be the true three pair lengths in C. The brackets below average uniformly over all packet/electrode pairs, except for local contrast (received packet/electrode pairs only, retaining the full group mean), the two local token losses (specified subsets of packet/node pairs) and outage loss (all fully missing packet/zone pairs). Norms and sums inside brackets are over the last axis. The factor 1/2 converts squared coefficient lengths to mean waveform power for this bank.

A fully missing zone has no electrode in `names`. Each recording includes at least one such event. For O, p is the current P row of the missing zone. Its conditional target q averages over unobserved zone draws to reduce sampling variance. Start at the true zone index immediately before this uninterrupted run of absence (zero at startup). The distribution q is the product of that point mass with the zone transition matrices in chronological order from the first absent packet through the current one. Each matrix uses that packet's true root, with one exception. When the current packet has M = 0, average its matrix over the current root using global_p for the true preceding root (initially zero). This exception applies only to the last matrix in this product. The hidden states are unavailable to the receiver.

For W and A on each fully missing zone condition on the **true current root** and **true immediately preceding zone index** (initially zero). Let Q be the corresponding zone_p row. Replace each electrode's squared loss by its expectation over all 625 paths below the true current root. For a path (z, a, b, c) from zone to electrode its weight is Q[z] times the three corresponding local transition entries for z→a, a→b and b→c. Compute the clean C and its pair lengths for each path, keeping the reported estimates fixed. Average the squared errors themselves, including the conditional variance. Elsewhere use realized clean signals. Local token losses always use realized indices.

For every local node v from 4 to 141, define its usual index as the first maximizer of `local_p[v-4, true_current_parent_index, :]`. A node is an innovation when its true current index differs from that usual index, and is conforming otherwise. Score the two subsets separately, including unmeasured branches. Each recording has both. In each subset, average the sum of squared differences between the supplied five probabilities and the true one-hot vector uniformly over its packet/node pairs.

| Axis | Loss per recording |
|---|---|
| W | Waveform power error ⟨sum(E²)⟩ / 2 in µV² |
| L | Local contrast error ⟨sum(R²)⟩ / 2 in µV² |
| A | Rhythm amplitude error ⟨sum((A − B)²)⟩ / 2 in µV² |
| I | Innovation Brier |
| F | Conforming Brier |
| O | Zone outage Brier ⟨1 + p·p − 2q·p⟩ |

Each regime averages its recording losses equally. Pooled losses average the four regime means equally. Reward is 1 only if all interface and physical checks pass and all 30 unrounded float64 losses are at or below their respective ceilings. Otherwise reward is 0.

| Ceiling | W | L | A | I | F | O |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 18.46 | 2.07 | 8.22 | 0.55 | 0.218 | 0.425 |
| Drift | 17.55 | 2.155 | 8.43 | 0.56 | 0.227 | 0.38 |
| Reseating | 17.65 | 2.145 | 8.29 | 0.56 | 0.217 | 0.38 |
| Impulses | 16.6 | 1.96 | 7.54 | 0.524 | 0.198 | 0.498 |
| Combined | 22.88 | 2.21 | 8.86 | 0.598 | 0.253 | 0.45 |
