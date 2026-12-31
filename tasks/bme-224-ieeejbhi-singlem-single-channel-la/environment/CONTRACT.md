# Single-electrode telemetry

## Scope and execution

Use the supplied Python 3 modules in the working directory. Complete the two methods at the ends of the files. The source through and including each indicated definition line (including its newline) is immutable, byte for byte. You may replace everything after that line in the respective file, including the stub docstring, and append helper functions or classes. Put imports in the editable portions. Only these two files are solution code. Leave all other files unchanged.

The verifier constructs an `adapter.Adapter()` with the supplied binary state, frozen parameters, evaluation mode and masking disabled. It runs on CUDA with float32 inference, the image’s default PyTorch precision settings, seed 0, deterministic PyTorch algorithms and the workspace configuration from the image. Preserve those settings and the existing forward path. Use the actual module calls, including hooks via positional input to the frozen model. No replacement weights, monkeypatching, external data, network, grader interaction or persistent state across calls. Work within 2 CPU threads. Peak candidate process RSS (Linux ru_maxrss) must be at most 3 GiB and peak PyTorch CUDA reserved memory at most 2 GiB. The candidate subprocess has 480 s for startup, all calls and output. Complete verification has 600 s.

## Acquisition and hidden state

Both methods take contiguous CUDA float32 rows [B,464]. Time increases to the right at 128 Hz, starting at sample 0. The latent target u is one uninterrupted, offline scalp EEG segment in µV, finite, |u| ≤ 100, with positive distortion denominator D below. In the quality batch, the simulated source undergoes nominal 0.5–50 Hz conditioning (fourth-order Butterworth forward and backward, including edge transients), amplitude scaling and small broadband readout noise (0.035 µV RMS nominal). Broadband readout noise, nonstationary rhythms, slow waves, evoked responses, spikes, residual ocular, muscle and contact artifacts all belong to the target.

The transmitter sees two cascaded digital faults after conditioning. Sample indices i start at 0.

1. A register contributes an unmarked offset a[i]. Zero to six disjoint runs last 1–24 samples each. A run adds a constant from {−48, −32, −16, 16, 32, 48} µV. At least 28 samples with zero offset separate runs and protect each record end. Elsewhere a is zero.
2. The two interleaved sample lanes have complementary gain errors. Each 116-sample page p = floor(i/116) has a hidden state g[p] in {−2/16, −1/16, 0, 1/16, 2/16}. A page boundary may retain the state, swap the lanes or load a different calibration. Offset runs can cross page boundaries. Each row has its own four states.
3. The only observed trace is x[i] = float32((u[i] + a[i]) · (1 + (−1)^i · g[p])), rounded once without clipping. A fault-free row has zero offset and zero gain errors. Only the transmitter is responsible for the acquisition path.

Neither u, regime, run count, locations, amplitudes nor lane calibration is supplied. Prevalence, duration and persistence can change with recording conditions. Broad excursions and high-frequency bursts in u can be genuine. All 464 observed samples are available together. Rows are independent. Do not mutate inputs or use information from other rows, their order or previous calls.

## Receiver

In `model.py`, implement `EEGEncoder.receive` under the line `    def receive(self, x):`. Return a finite CUDA float32 tensor [B,2,4,16]. Apply this method directly to its argument, with no acquisition correction inside the receiver. Axis 1 selects the client, in order of first sample 0 then 48. Axis 2 indexes four consecutive analysis tokens. For client offset o and token j=0,…,3 the input to the existing encoder is samples o+96j through o+96j+127 inclusive, multiplied by float32 0.01. There is no further normalization, detrending, inter-token padding or wrap. Any unused prefix or suffix is excluded from that client's view. Positions restart at zero for each client and each row. The four tokens of one view form one context. The existing forward method, including its replicated local boundaries and global context, defines the output coordinates in native order, using the first element of its return tuple. No pooling or feature rescaling.

A client may choose either electrode orientation after transmission. The client multiplies its entire trace by +1 or −1 **before** invoking the receiver. Each invocation of `receive` processes only the supplied orientation, returning the same two-grid shape. The one packet has to work for every combination of the two clients’ sign choices. No orientation metadata, retransmission or second packet is available.

Support input gradients. For a seven-row probe before packing, both the output and the vector-Jacobian product with respect to the microvolt input for a supplied cotangent in [−1,1] must match the frozen CUDA evaluation elementwise within 0.00002 + 0.0001 times the absolute reference. The vector-Jacobian product is the gradient of the sum of elementwise products over all output indices.

## Transmitter and wire format

In `adapter.py`, implement `Adapter.pack` under the line `    def pack(self, x):`. It receives inputs without gradient tracking. Use `self.model.receive` on CUDA as part of packet encoding for every row. For each pack call the verifier counts at least B CUDA float32 rows through this method, and between 2B and 448B views inclusive through the supplied model's forward hooks. Each positional CUDA float32 input of shape [v,4,128] consumes v views, including all probes, repeats and subbatches. Backpropagation itself consumes no views. Both signs count toward the same budget. The convolutional and global attention modules must execute on CUDA. Per pack call the supplied convolutional module must process exactly four [1,128] tokens per view and the supplied global encoder exactly one four-token sequence per view. Use positional CUDA float32 tensors for these calls. Do not create another encoder or invoke copies of these modules. All encoder evaluations must go through the hooked model. The separate receiver probe is outside this budget and requires at least 14 views.

Support B from 1 to 192. Before two independently shuffled quality batches of 192 each, the verifier checks interface, wire and execution rules on batches of sizes 1, 4, 4 including low-amplitude and near-bound traces. The two four-row calls differ by a permutation. For each of the six metrics below computed over those four records (fault-free), |a−b| / max(a,b,0.05) must be ≤ 0.15 between the two orders. Quality limits apply to the 384 quality rows combined. Return [B,464] CUDA `torch.int16`, one row of signed quantizer codes per trace.

The dense return is a convenient representation of a sparse packet. Each nonzero code consumes one slot with a 9-bit index and a signed 16-bit value. The hard limit is 164 slots per trace, with no borrowing, side information or alternate decoder. Unused positions are zero. Every representable int16 code is allowed. No particular coefficient selection, rounding or tie policy is required. Equal scores and limits pass. There is no sort order to transmit beyond increasing index.

For a code row q, the reconstructed microvolt trace y is `scipy.fft.idct(q.astype(float64)/128, type=2, norm="ortho")` along time, using all 464 entries. Thus coefficient k indexes the orthonormal cosine basis at k·128/(2·464) Hz. No overlap-add, extrapolation, deblocking, clipping or postfilter is applied. Every decoded sample must be within [−100,100] µV inclusive.

## Distortion

Promote pre-fault samples u to float64 for all physical metrics. Use the unrounded reconstruction y. Let D be the sum of the smallest 300 squared magnitudes of `scipy.fft.dct(u, type=2, norm="ortho")`, counting multiplicity. Ties do not affect the sum. This is the trace-specific squared error floor at the packet capacity with real-valued amplitudes. Let e = y − u. The following are **squared** contributions, one per trace.

* W measures excess waveform error, max(0, sum(e²)/D − 1).
* H measures fast residual energy. For F = `numpy.fft.rfft(e, norm="ortho")` over the entire row, H = 2 sum(|F[k]|² for k=48,…,181)/D. These positive bins are inside 13–50 Hz inclusive. The DFT has a rectangular window, no padding, and bin spacing 128/464 Hz.
* L measures slow and rhythmic residual energy, (|F[0]|² + 2 sum(|F[k]|² for k=1,…,47))/D.
* T protects local morphology. For every start i=0,…,432, take the sum of e² from i through i+31 inclusive. T is 464/32 times the largest such sum divided by D.
* R0 and R48 measure worst-polarity feature distortion at each grid offset o. For s in {+1, −1}, independently evaluate the receiver on float32(s·u) and float32(s·y), with the receiver's usual scaling. For this trace, offset and sign let E(o,s) equal 1,000,000 times the mean squared coordinate difference over the 4×16 outputs at o, subtracting and accumulating in float64. The squared contribution for offset o is max(E(o,+1), E(o,−1)). Take the maximum separately for each trace and offset **before** aggregation.

Each reported metric is the square root of the arithmetic mean of the corresponding squared contributions over the indicated traces. All traces have equal weight. The independent scoring receiver uses the original frozen channel extractor. Each regime pairs two recording conditions (32 traces each) and has its own fault statistics. Each quality batch contains 16 traces of each condition. The pooled limits and every one of the six acquisition regime limits (64 traces each) must all hold. Reward is binary, with zero for any missing, malformed, nonfinite or out-of-bounds result or failed requirement.

| Scope | W | H | L | T | R0 | R48 |
|---|---:|---:|---:|---:|---:|---:|
| All traces | 0.61396 | 1.35948 | 0.11200 | 1.82374 | 0.10288 | 0.10191 |
| Rhythms (alpha and sensorimotor) | 0.60955 | 1.37807 | 0.11032 | 1.83902 | 0.10356 | 0.10396 |
| Sleep (spindles and slow waves) | 0.58617 | 1.36006 | 0.11088 | 1.87330 | 0.09877 | 0.09828 |
| Fast activity (coupling and broadband) | 0.72369 | 1.43239 | 0.12106 | 1.91339 | 0.11864 | 0.11718 |
| Evoked and spike-wave transients | 0.56002 | 1.36029 | 0.10500 | 1.80766 | 0.09671 | 0.09562 |
| Stimulus switches and blinks | 0.60635 | 1.37734 | 0.11880 | 1.85026 | 0.10678 | 0.10463 |
| Muscle and contact artifacts | 0.65297 | 1.40026 | 0.11666 | 1.86209 | 0.10275 | 0.10177 |
