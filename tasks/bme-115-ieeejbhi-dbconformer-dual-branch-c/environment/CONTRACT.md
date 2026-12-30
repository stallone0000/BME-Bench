# Motor-strip monitor

Recover the clean scalp voltages of a synthetic EEG bench phantom and preserve the calibrated monitor’s response. The limits are engineering targets for this phantom and have no diagnostic interpretation.

## Arrival and units

Each of 12 independent subjects supplies six consecutive windows. A new process and a new `alignment.Stream()` start each session. `step(packet)` receives one complete four-second window. Its result is final before the next packet arrives. Use only this packet, earlier packets of this session and the supplied workspace. Do not persist data across sessions. There are no labels or extra calibration trials.

Windows abut without overlap or padding. The session clock at window j is 4j + t seconds, starting at j = 0. Samples n = 0,…,1023 occur at t = n/256 seconds relative to the current window. The reference and polarity are fixed. All voltages are in microvolts. Electrode indices c start at 0. Read the following grid left to right, then top to bottom, skipping the hole at FCz.

    FC5 FC3 FC1  ·  FC2 FC4 FC6
     C5  C3  C1 Cz   C2  C4  C6
    CP5 CP3 CP1 CPz CP2 CP4 CP6

Each packet is a dictionary of finite NumPy float64 arrays except for the Boolean mask.

| Key | Shape | Meaning |
|---|---|---|
| y | 20 × 1024 | Delivered samples, zero wherever unavailable |
| valid | 20 × 1024 | True for available entries, including unmarked faults |
| modes | 20 × 8 | Orthonormal clean spatial modes, fixed for the session |
| pilot | 1024 | Common calibration voltage, identically zero between resets |
| aux | 2 × 1024 | Synchronous eye and motion/muscle witnesses |
| basis | 9 × 1024 | Hat functions B[k,n] = max(0, 1 − abs(2t − k)), k = 0,…,8 |
| sigma | 20 × 1 | Sensor noise standard deviation before censoring |

## Acquisition

X is the unknown clean 20 × 1024 field. Each column belongs to the span of modes. Its unwindowed 1024-point real DFT has support only at bins 16 through 160 inclusive (4–40 Hz). Colored activity and varying mu and beta rhythms include lateralized suppression and rebound. Neither amplitude nor spectrum is fixed. Witnesses may correlate with X.

The first window and one further window (j = 2, 3 or 4) start new electronics configurations. Exactly these windows have a nonzero pilot. A reset replaces all bridge conductances, fractional delays and base gains, clears the delay buffer and initializes gain. The conductances, delays and base gains remain fixed until the next reset. X and the online covariance keep their original electrode coordinates throughout. Every window, including a reset window, counts toward every applicable score.

### Workload envelope

The clean RMS over all electrodes and samples in a window lies in [3.85, 4.15] microvolts. Each window has twelve lower-noise contacts and eight higher-noise contacts. Their individual sigma values, as fractions of that RMS, are independently uniform in [0.015, 0.0165] and [0.12, 0.135] respectively. The spectral condition number (largest divided by smallest singular value) of the bridge inverse applied to the eight spatial modes lies between 1.5 and 3.5. This refers to the map from mode coefficients to U before delay and excludes the additive drive. To select the lower-noise contacts each window, the bench draws 60 independent uniform twelve-contact subsets without replacement within each draw. It uses the first subset attaining the smallest spectral condition number of the corresponding twelve rows of this map.

Between 18% and 26% of entries are unavailable per window. Eight disjoint outages each remove six to eight consecutive samples on every electrode. Three groups of six contacts (eight for bank loss and combined sessions) each lose 90 consecutive samples and these losses can overlap outages. Each group independently samples half its contacts uniformly without replacement from each noise stratum. Group start indices are 340k plus an integer from 0 through 244 for k = 0, 1, 2. Each outage starts 5 through 114 samples into a different 128-sample block. Additional independent entry losses have probability 0.062. The bench redraws the loss pattern until the fraction and simultaneous loss bounds hold. The longest simultaneous loss within a window is six to eight samples. ADC clipping removes entries whose absolute noisy voltage before unmarked faults is at least 18 microvolts. A clipped sample and any other unavailable sample are represented identically. Neither the mask nor a window edge implies periodic extension of the analog state. The DFT support test alone uses the finite window with no padding.

### Bridging and sampling

There is one undirected edge e for each horizontally or vertically adjacent pair of occupied grid sites. No edge crosses a hole. Let d_e be the difference of the two corresponding unit vectors in dimension 20. The dimensionless conductance h_e is unknown in [0, 0.62]. The pre-sampling voltage U solves

    (I + sum_e h_e d_e d_eᵀ) U = X + P.

The calibration drive uses two half-second intervals on each reset. Define J[n] = 1 for n = 0,…,127 or 512,…,639 in a reset window, and zero at all other times, including every sample of a window without reset.

    pilot[n] = 2.8 J[n] sin(2π 64 t)
    P[c,n] = pilot[n] + 9 J[n] sin(2π (76 + 2c) t)

All tones start at zero phase. No tone is applied outside J, including at n = 128 and 640. Each channel has an unknown fractional sample delay δ_c in [0.03, 0.42]. The pickup and the delayed voltage combine before gain as

    V[c,n] = (1 − δ_c) U[c,n] + δ_c U[c,n−1]
             + A[c,n] aux[0,n] + D[c,n] aux[1,n].

U[c,−1] is zero on reset and otherwise equals the previous window’s final U[c,1023]. Each row of A and D is a signed linear combination of B’s nine rows. Coefficients can change every window and are typically of order tenths. The witnesses do not pass through the bridge or the delay.

### Automatic gain and digitization

Each contact has an unknown dimensionless base b_c in [0.82, 1.23]. Its initial gain knot g[c,0] is b_c on reset and the preceding window’s g[c,8] otherwise. For k = 0,…,7 the detector measures mean square voltage in the full 128-sample block starting at 128k. The bench interpolates between the two endpoint gains over that buffered block.

    q[c,k] = sum_{n=128k}^{128k+127} V[c,n]² / 128
    g[c,k+1] = 0.42 g[c,k] + 0.58 b_c (0.60 + 0.69 / (1 + q[c,k]/36))
    G = g B
    y[c,n] = G[c,n] V[c,n] + noise[c,n] + fault[c,n]   where valid[c,n].

The scale 36 is in squared microvolts. Neither digitization noise, faults nor missing data interrupt the analog path or its memory. Noise is independent zero-mean Gaussian with the supplied scale. Most available entries have zero fault. The digitizer fault model includes unmarked single-sample jumps of ±14 microvolts and settling transients on individual channels. A transient adds s · 8 exp(−l/10) microvolts at offsets l = 0,…,17 from onset, with a fixed sign s in {−1,+1} per event and zero elsewhere. Events can overlap and add. They begin and end within a window, continue through gaps and are added after clipping decisions. Their positions, signs and counts are unknown. Across a full window, at most 5% of all grid entries are affected before masking. Censoring includes saturation, contact loss, grouped packet loss and total outages. Some entire time instants can be unavailable. Both X and G are required on the full grid.

## Integration and hard checks

Change both `alignment.py` and `decoder.py`. Keep `blocks.py` and `calibration.bin` byte-identical. The verifier checks these four files against the starter and imports your code from `/workspace`. Additional local Python modules are allowed. Keep stdout free for the harness. Do not use external data, train the model, replace calibrated components, alter the loaded graph or its state, access the grader or hidden data, manipulate processes or interfere with verification.

* `alignment.Stream().step(packet)` returns a tuple `(x, gain, z)` of finite NumPy float64 arrays each of shape (20,1024). They estimate X, G and the dimensionless aligned decoder input. You may change or replace the starter’s `recover` helper.
* Require max abs(x) ≤ 100. Both the spatial residual x − modes modesᵀ x and the inverse DFT after zeroing admitted bins and their conjugates must have max absolute entry ≤ 1e-6.
* Every gain entry must lie in [0.45, 1.60]. With K = gain B⁺ using the Moore–Penrose inverse, max abs(gain − K B) must be ≤ 1e-6. At a reset every initial knot K[c,0] must lie in [0.82 − 1e-6, 1.23 + 1e-6]. Otherwise it must agree with the previous submitted K[c,8] within absolute error 1e-6.
* Retain the supplied top-level `alignment.EA_online(x, R, sample_num)` function with its executable body unchanged (syntax tree comparison excluding the docstring). Call it once per step through that module binding, on the exact returned x, previous reference and previous window count j, starting with zero reference and j = 0. Its reference is the arithmetic mean of the first j+1 sample covariance matrices of submitted x, each centered within its window with divisor 1023. Both prior and updated references are checked entrywise against the chronological values with tolerance 1e-8 + 1e-10 times the absolute reference entry. Do not restart alignment on a cap reset.
* Require z = W x within maximum absolute error 1e-6. W is the symmetric positive definite inverse square root of the updated reference plus I. The diagonal load is one square microvolt. Multiply x as returned.
* The verifier initializes `decoder.Monitor()`, a subclass of `blocks.Backbone`, using `load_calibration`. It runs in evaluation and inference mode on z converted to CPU float32 with shape (1,1,20,1024). Use the supplied layer boundaries. The temporal convolution pads 31 zeros on either side and its pooling covers consecutive nonoverlapping blocks of 128 starting at sample zero. The electrode convolution pads 12 zeros on either side, with stride 5 and first center at sample zero. The network carries no convolution history across windows. Preserve all calibrated parameters, buffers and layer types. Each forward must call `embedding`, `channel_embedding`, `temporal_transformer`, `spatial_transformer`, `spatial_attn_pool` and `classifier` exactly once using the existing graph.
* Return a tuple `(t, a, o)` of finite CPU float32 tensors. t has shape (1,8,40) and contains the final temporal encoder states in chronological order before pooling. a has shape (1,20) and contains the normalized electrode weights actually used in spatial pooling in cap order. o has shape (1,2) and contains both raw classifier logits in stored order. Maximum absolute errors against independent inference on submitted z are 2e-5, 1e-7 and 2e-5 respectively. The same 2e-5 absolute tolerance applies to each of the six traced module inputs and outputs (for the classifier, its logits). Weights must be nonnegative with sum within 1e-6 of one.

## Fidelity and decision integrity

Electrode weights a and logits o come from independent replay on submitted z. Clean weights H and logits O use X, the reference’s own chronological alignment with identical conventions and the same frozen network. Define m = o[0,1] − o[0,0] and M = O[0,1] − O[0,0]. Whenever abs(M) ≥ 3, require m M > 0. One confident reversal or tie fails the run.

Logit differences and electrode weight differences are formed in float32. The weight sum for fidelity, squaring and averaging use float64. E denotes the mean of squared entries. A lowercase subscript u restricts both operands to unavailable entries in this window. All windows have unavailable entries and positive denominators.

| Axis | Squared contribution per window |
|---|---|
| Field | E(x − X) / E(X) |
| Erased | E((x − X)ᵤ) / E(Xᵤ) |
| Gain | E(gain − G) |
| Weights | (0.5 times the sum of absolute entries of a − H)² |

Each of the twelve stress regimes has one independent six-window session. Its score on each axis is the square root of the arithmetic mean of its six contributions. The pooled score is the square root of the arithmetic mean of all 72 contributions. Eight ordinary sessions stress conductive bridging, transient faults, full outages, delay, bank loss, rebound, base gain dispersion or dense bridging with transients. Three high-pickup sessions emphasize larger eye or muscle excursions or both with stronger coupling. One combined session stacks dense bridging, both large witnesses, extended outages, wider bank loss and frequent faults. Apply the corresponding session limits separately to every subject. These are generator categories, with no regime label provided to the monitor. Every bound is inclusive and evaluated before rounding.

| Scope | Field | Erased | Gain | Weights |
|---|---:|---:|---:|---:|
| Pooled | 0.02582 | 0.04302 | 0.00666 | 0.00001195 |
| Ordinary except bank loss | 0.0278 | 0.045 | 0.0083 | 0.0000154 |
| Bank loss session | 0.037 | 0.071 | 0.009 | 0.0000188 |
| High-pickup session | 0.0255 | 0.045 | 0.0087 | 0.000014 |
| Combined session | 0.042 | 0.075 | 0.0087 | 0.0000178 |

Reward is 1.0 only when every integration check, invariant and fidelity limit passes, otherwise 0.0. Use deterministic CPU computation with one numerical thread per process. The offline verifier has two CPU cores, no GPU and a 540 s internal timeout within a 600 s budget. Up to two independent subjects run concurrently. The sum of verifier, launcher and all worker resident memory sampled every 50 ms must stay within 3 GiB. Shared pages count in both processes. The public smoke fixture checks the interface only.
