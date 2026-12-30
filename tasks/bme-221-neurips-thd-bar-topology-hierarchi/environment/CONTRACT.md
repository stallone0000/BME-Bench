# Streaming scalp receiver

## Interface and time

Complete `NormMSVectorQuantizer.forward(self, frame)` in `model/norm_ms_quantizer.py`. All edits in that file must follow the unchanged line `    # Editable streaming encoder` including its newline. You may add local helper modules. Leave the package initializer, fixed prefix and `model/standard_1020_chorder.py` unchanged. The receiver independently loads the fixed geometry and decoder. Only responses through this class count.

A Python process instantiates the class with no arguments once per recording. Each call receives one dict for the entire current second in order. At time index t, sample j is at (200t+j)/200 seconds from recording start, j=0…199. The reference is the recorder's fixed external reference. No rereferencing, inter-packet overlap, padding, warmup or delayed revisions. All sensor values and coefficients use microvolts. No phase extrapolation across packet boundaries is implied. Only current and past packets of this recording may inform the answer. Reset state between recordings. No side channels, test access, files of predictions, network, subprocesses or changes to evaluation code. Reserve stdin and stdout for the caller. Deterministic CPU execution, two CPUs and a 3 GiB total working set including receiver, with 600 seconds for the complete verification. The suite has twelve independent regimes of five recordings each, with at most 32 packets per recording.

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
* For each received electrode, the measured waveform uses C plus the additive pickup row from `field` for the one current pickup state shared by the cap, plus six independent zero-mean Gaussian coefficient errors with corresponding positive standard deviations `sigma`. There is also independent background noise in the orthogonal complement of the bank, formed by orthogonally projecting white Gaussian noise (1.5 µV standard deviation) onto that complement. Sensor errors and backgrounds are independent across electrodes and packets and independent of the latent draws.

## Output and physical checks

Return a pair of NumPy float64 arrays (P, A) with finite entries.

* P (142,5) reports the current marginal probability of each index at each node, given the data received so far. Entries must be nonnegative, at most 1 + 1e-9, and each row sum within 1e-7 of one. The receiver uses the rows as supplied, without rounding or renormalization. Its waveform estimate uses coefficient rows D from `decode` with P in place of one-hot rows, i.e. each contribution is averaged under that node's reported row.
* A (90,3) reports expected clean band amplitudes given the same data, in canonical electrode order. Each value must lie in [0,100] µV. For each electrode and band it must be at least the corresponding pair length in D and at most the sum over its five nodes of the expected pair length of that node's individual contribution under P. Both inequalities allow 1e-6 µV absolute error.

No class decision or unique optimum is required. Ties in estimates are unrestricted. All samples count, including those in the first and last packets. Any exception, invalid response or physical violation fails the run.

## Scoring

For one recording let E = D − C. Let R be E minus its within-group mean at scale 2, computed separately for every frame and coefficient over all electrodes in the electrode's group (including itself). Let B be the true three pair lengths in C. The brackets below average uniformly over all packet/electrode pairs, except for token loss (all packet/node pairs) and outage loss (all fully missing packet/zone pairs). Norms and sums inside brackets are over the last axis. The factor 1/2 converts squared coefficient lengths to mean waveform power for this bank.

A fully missing zone has no electrode in `names`. Each recording includes at least one such event. For outage scoring, let p be its current P row and q be the `zone_p` row for the **true** current root and **true** preceding zone index (initially zero). Because that zone has no current measurements, the grader averages its categorical Brier loss over the conditional draw q to reduce sampling noise. The hidden states used to select q are unavailable to the receiver.

| Loss (lower is better) | Definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Waveform (µV²) | ⟨sum(E²)⟩ / 2 | 18.15 | 21.95 |
| Local contrast (µV²) | ⟨sum(R²)⟩ / 2 | 9.42 | 11.15 |
| Rhythm amplitude (µV²) | ⟨sum((A − B)²)⟩ / 2 | 10.84 | 12.5 |
| Token Brier | ⟨sum((P − one_hot(true index))²)⟩ | 0.46 | 0.534 |
| Zone outage Brier | ⟨1 + p·p − 2q·p⟩ | 0.187 | 0.231 |

A regime score averages its five recording losses equally. Pooled values are arithmetic means of the twelve regime scores. Reward is 1 only when all physical and interface checks pass, each regime meets all five individual ceilings and all five pooled ceilings hold. Otherwise reward is 0. Comparisons use unrounded float64 values, inclusive at equality.
