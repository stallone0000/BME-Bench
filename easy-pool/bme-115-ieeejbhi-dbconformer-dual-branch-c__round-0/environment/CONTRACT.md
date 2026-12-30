# Wearable motor-strip monitor

## Scope

Recover the clean scalp field of a calibrated bench phantom and maintain a frozen monitor's response. This is a synthetic signal-integrity test. Its limits have no diagnostic or treatment interpretation.

There are 12 independent sessions from distinct phantom subjects. Each contains six consecutive four-second windows. The cap and the channel order remain fixed in a session. There is no labeled calibration period. A new stream starts each session. A whole current window is available, including both edges. Access to later windows, outcomes, hidden data or previous sessions is forbidden.

## Measurements

Each call to step supplies one dictionary of NumPy arrays. Real arrays are finite float64. The sampling rate is 256 Hz, with sample n at n/256 seconds relative to the start of its window, n = 0 through 1023. Rows follow the fixed order FC5 FC3 FC1 FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6. All electrode and witness voltages are in microvolts, relative to the cap reference. Positive polarity is preserved. No further re-referencing is implicit.

| Key | Shape | Meaning |
|---|---|---|
| y | 20 × 1024 | Digitized voltage, zero at unavailable entries |
| valid | 20 × 1024 | Boolean availability. True entries can still be corrupted |
| modes | 20 × 8 | Orthonormal spatial modes of the subject's clean scalp field |
| pilot | 1024 | Measured common calibration voltage applied before gain |
| aux | 2 × 1024 | Synchronous eye and muscle/motion witness voltages |
| basis | 9 × 1024 | Dimensionless time profiles for the electrode electronics |
| sigma | 20 × 1 | Per-channel standard deviation of additive sensor noise in microvolts |

For an available entry at contact c and sample n the physical observation is

    y[c,n] = G[c,n] (X[c,n] + pilot[n])
             + A[c,n] aux[0,n] + B[c,n] aux[1,n] + noise[c,n] + fault[c,n].

X is the unknown clean 20 × 1024 voltage. Every column is in the span of modes. In the unwindowed 1024-point real DFT, only bins 16 through 160 inclusive may carry clean signal. The phantom has a colored background, changing sensorimotor rhythms near 8–13 Hz and 15–30 Hz, lateralized desynchronization and post-imagery rebound. Signal power, peak frequency and activation timing vary. The dominant sources can be locally concentrated. There is no fixed clean power per electrode or per window.

Each row of each dimensionless field G, A and B is a linear combination of the supplied basis rows. These rows are nonnegative piecewise-linear hat functions that sum to one. Coefficients correspond to equally spaced knots from 0 through 4 s inclusive. The gain knots lie in [0.5, 1.55]. Witness coupling is signed and typically of order tenths. The pilot is a sinusoid above the clean band and below Nyquist. There is no phase ambiguity in the supplied traces. Witness pickup is additive after gain. The curves can change between windows. Neither witness is assumed orthogonal to the clean field.

Noise is independent zero-mean Gaussian with the indicated scale before censoring. Faults include unmarked electrode transients and bursts, possibly spanning many adjacent samples. Most available entries have zero fault. Availability accounts for saturation, packet loss and prolonged contact loss. Missing entries can be clustered in space and time, including entire unavailable sampling instants. Hidden sessions vary the recording conditions and their combinations. The physical model describes the clean component even at unavailable entries.

## Integration contract

Change both `alignment.py` and `decoder.py`. Extra local Python modules are allowed. Leave `blocks.py` and `calibration.bin` byte-identical. The verifier checks these four files against the starter, imports your code from `/workspace` and traces the calls below. Keep stdout free for the harness. Use stderr for diagnostics. No external data, training, access to the grader, process manipulation, changes to the loaded graph or replacement of its modules are permitted.

* `alignment.Stream()` starts empty. Its `step(packet)` returns a tuple `(x, gain, z)` of three finite NumPy float64 arrays, each 20 × 1024. The first two estimate X and G on the entire grid. The last is the dimensionless decoder input. A and B are not returned. The helper `recover` is an editable integration point.
* Use the existing `alignment.EA_online` once per step to maintain the session reference. For the first i windows including the current one, R is the arithmetic mean of their 20 × 20 sample covariance matrices of returned x. Each covariance uses channel-wise centering within that window and divisor 1023. The required z is W x, where W is the unique symmetric positive definite matrix satisfying W (R + I) W = I. The diagonal load is 1 square microvolt. The multiplication acts on x as returned. The largest absolute element error in z may not exceed 1e-6.
* The verifier initializes `decoder.Monitor()`, a subclass of `blocks.Backbone`, with `load_calibration` and runs it in evaluation and inference mode. Input is z converted to CPU float32 with shape (1, 1, 20, 1024). Preserve the supplied graph and invoke each of `embedding`, `channel_embedding`, `temporal_transformer`, `spatial_transformer`, `spatial_attn_pool` and `classifier` exactly once per forward call. The starter's two-output API is incomplete.
* Return a tuple `(t, a, o)` of finite CPU float32 tensors. t has shape (1, 8, 40) and contains the final temporal encoder states in chronological order before pooling. a has shape (1, 20) and contains the normalized electrode weights used in spatial pooling in cap order. o has shape (1, 2) and contains the two raw classifier logits in stored order. Maximum absolute differences from independent inference on the submitted z must be at most 2e-5, 1e-7 and 2e-5 respectively. Each weight must be nonnegative and the sum within 1e-6 of one.

All constraints apply on every window including the first. Every x must have absolute values at most 100 microvolts. Both its component orthogonal to the supplied spatial span and its out-of-band component must have maximum absolute sample value at most 1e-6 microvolts. The latter uses the inverse DFT with the admitted bins and their conjugates zeroed. Gain must lie in [0.45, 1.60] with maximum absolute residual from orthogonal projection onto the row span of basis at most 1e-6.

## Fidelity and decision integrity

The reference uses true X, its own chronological R with identical conventions and the same frozen network. Scored network outputs are independently replayed on submitted z. For each window let T, H and O denote the clean counterparts of t, a and o, and let m = o[0,1] − o[0,0], M = O[0,1] − O[0,0]. When |M| ≥ 3, m M must be strictly positive. One confident reversal or tie fails the run.

Let E(v) mean the arithmetic mean of squared entries of v. Subscript U restricts to unavailable entries of this window. Each window has unavailable entries and positive denominators. Each row below specifies a squared error contribution. A lock value is the square root of the arithmetic mean of those contributions over its windows. The pooled lock uses all 72 windows, and a separate lock applies to each six-window session. All upper limits are inclusive and comparisons use unrounded values.

| Axis | Contribution per window | Pooled maximum | Each session maximum |
|---|---|---:|---:|
| Scalp field | E(x − X) / E(X) | 0.092 | 0.120 |
| Erased field | E((x − X)ᵤ) / E(Xᵤ) | 0.150 | 0.195 |
| Gain | E(gain − G) | 0.0196 | 0.037 |
| Temporal state | E(t − T) | 0.083 | 0.131 |
| Electrode weights | (0.5 times the sum of absolute entries of a − H)² | 0.000032 | 0.000039 |
| Decision margin | (m − M)² | 0.162 | 0.308 |

Reward is 1.0 only if every integration check, invariant and lock passes, otherwise 0.0. The verifier runs once on two CPU cores with no GPU, one numerical thread per process and a 540 s internal timeout within a 600 s verification budget. Keep total memory within 3 GiB. Use deterministic computations. The public smoke case checks the interface only and has no fidelity targets.
