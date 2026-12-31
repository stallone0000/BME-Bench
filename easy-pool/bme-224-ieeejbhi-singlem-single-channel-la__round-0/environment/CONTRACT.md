# Single-electrode telemetry

## Scope and execution

Use the supplied Python 3 modules in the working directory. Complete the two methods at the ends of the files. The source through and including each indicated definition line (including its newline) is immutable, byte for byte. You may replace everything after that line in the respective file, including the stub docstring, and append helper functions or classes. Put imports in the editable portions. Only these two files are solution code. Leave all other files unchanged.

The verifier constructs an `adapter.Adapter()` with the supplied binary state, frozen parameters, evaluation mode and masking disabled. It runs on CUDA with float32 inference, the image’s default PyTorch precision settings, seed 0, deterministic PyTorch algorithms and the workspace configuration from the image. Preserve those settings and the existing forward path. Use the actual module calls, including hooks via positional input to the frozen model. No replacement weights, monkeypatching, external data, network, grader interaction or persistent state across calls. Work within 2 CPU threads, 3 GiB total memory and 2 GiB GPU memory (including the peak PyTorch reserved allocation). The complete verification timeout is 600 s.

Inputs are contiguous CUDA float32 tensors of shape [B,464]. Rows are independent, time increases to the right, sample n is at n/128 seconds for n=0,…,463. Values are in microvolts relative to the acquisition reference. Each row is one uninterrupted offline scalp EEG segment after nominal 0.5–50 Hz conditioning, with finite samples of magnitude at most 100 and positive distortion denominator as defined below. The suite varies rhythmic activity, event-related changes, colored background and residual artifacts. There are no timestamps to estimate or rejected samples to bridge. The first and last samples are real. All 464 samples are available together. Do not mutate inputs or infer groups from batch order.

## Receiver

In `model.py`, implement `EEGEncoder.receive` under the line `    def receive(self, x):`. Return a finite CUDA float32 tensor [B,2,4,16]. Axis 1 selects the client, in order of first sample 0 then 48. Axis 2 indexes four consecutive analysis tokens. For client offset o and token j=0,…,3 the input to the existing encoder is samples o+96j through o+96j+127 inclusive, multiplied by float32 0.01. There is no further normalization, detrending, inter-token padding or wrap. Any unused prefix or suffix is excluded from that client's view. Positions restart at zero for each client and each row. The four tokens of one view form one context. The existing forward method, including its replicated local boundaries and global context, defines the output coordinates in native order, using the first element of its return tuple. No pooling or feature rescaling.

Support input gradients. For a seven-row probe before packing, both the output and the vector-Jacobian product with respect to the microvolt input for a supplied cotangent in [−1,1] must match the frozen CUDA evaluation elementwise within 0.00002 + 0.0001 times the absolute reference. The vector-Jacobian product is the gradient of the sum of elementwise products over all output indices.

## Transmitter and wire format

In `adapter.py`, implement `Adapter.pack` under the line `    def pack(self, x):`. It receives inputs without gradient tracking. Use `self.model.receive` on CUDA as part of packet encoding for every row. The verifier monitors calls to this method (at least B input rows in total during packing) and CUDA forward execution in both stages. The quality batch contains 192 rows in shuffled order. Support smaller batches down to one for development. Return [B,464] CUDA `torch.int16`, one row of signed quantizer codes per trace.

The dense return is a convenient representation of a sparse packet. Each nonzero code consumes one slot with a 9-bit index and a signed 16-bit value. The hard limit is 164 slots per trace, with no borrowing, side information or alternate decoder. Unused positions are zero. Every representable int16 code is allowed. No particular coefficient selection, rounding or tie policy is required. Equal scores and limits pass. There is no sort order to transmit beyond increasing index.

For a code row q, the reconstructed microvolt trace y is `scipy.fft.idct(q.astype(float64)/128, type=2, norm="ortho")` along time, using all 464 entries. Thus coefficient k indexes the orthonormal cosine basis at k·128/(2·464) Hz. No overlap-add, extrapolation, deblocking, clipping or postfilter is applied. Every decoded sample must be within [−100,100] µV inclusive.

## Distortion

Promote original samples x to float64 for all physical metrics. Use the unrounded reconstruction y. Let D be the sum of the smallest 300 squared magnitudes of `scipy.fft.dct(x, type=2, norm="ortho")`, counting multiplicity. Ties do not affect the sum. This is the trace-specific squared error floor at the packet capacity with real-valued amplitudes. Let e = y − x. The following are **squared** contributions, one per trace.

* W measures excess waveform error, max(0, sum(e²)/D − 1).
* H measures fast residual energy. For F = `numpy.fft.rfft(e, norm="ortho")` over the entire row, H = 2 sum(|F[k]|² for k=48,…,181)/D. These positive bins are inside 13–50 Hz inclusive. The DFT has a rectangular window, no padding, and bin spacing 128/464 Hz.
* R0 and R48 measure feature distortion in the two views. Independently evaluate the receiver on x and on y cast to float32 before scaling. For each offset use 1,000,000 times the mean squared coordinate difference across its 4×16 outputs, with subtraction and accumulation in float64.

Each reported metric is the square root of the arithmetic mean of the corresponding squared contributions over the indicated traces. All traces have equal weight. The independent scoring receiver uses the original frozen channel extractor. The pooled limits and every one of the 12 individual regime limits (16 traces each) must all hold. Reward is binary, with zero for any missing, malformed, nonfinite or out-of-bounds result or failed requirement.

| Scope | W | H | R0 | R48 |
|---|---:|---:|---:|---:|
| All traces | 0.77 | 1.42 | 0.154 | 0.154 |
| Each regime | 1.00 | 1.56 | 0.184 | 0.180 |
