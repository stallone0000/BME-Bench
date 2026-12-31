# Split-clock scalp recording

## Entry point and scope

Edit `frontend.py` below the line `    # BEGIN SUBMISSION`. Keep the entire prefix through that line byte-for-byte unchanged. Replace the starter implementation of `Mixer.decode(self, x, missing, features)`. Imports inside the method and additional Python modules under /workspace are fine. The grader imports the file and calls `Mixer(f).eval().restore(x, missing)` on CPU under torch.no_grad() once per session, in a process with /workspace on the module path and an unrelated working directory. No external program or saved answer is called. Only the supplied arrays and route metadata may inform reconstruction. Keep inputs and the fixed operators unchanged. Do not inspect verifier data or state, change the evaluation process, or use cross-session state. The task is offline and deterministic. Seed any randomness. Allow 500 seconds total for the worker, two CPU threads and at most 3 GiB including the verifier. No network, GPU or external checkpoints.

Use all windows in the current session if desired. There is no causal restriction. Each scored session contains B=32 independent four-second windows of one virtual subject with a common electrode layout. Windows are not contiguous. An electrode has the same row within a session. Row order across sessions has no anatomical meaning. The smoke case has one synchronous window and only checks the interface.

## Axes and clocks

All indices start at zero. Scored sessions use C in {24,32} and sample rate f in {256,512} Hz. T=4f and L=self.patch_len=f/2. Master sample n has time n/f seconds from that window's start. Patch p in 0 through 7 covers integer samples [pL,(p+1)L). No partial patch, inserted gap or implicit inter-window padding.

* `x` is float32 NumPy [B,C,T] in standardized potential units. One unit is the nominal RMS amplitude of the volume-conducted component, about 10 microvolts. Preserve this scale and sign. There is no per-window renormalization at scoring.
* `missing` is bool NumPy [B,C,8]. True means an entire packet is unavailable and its samples in x are exactly zero. Other zeros have no special meaning.
* `features` is float32 NumPy [B,8C,L]. Token 8c+p holds one within-patch normalized mixture of wavelet scales computed from the received signal after zero filling. The fixed `Mixer.tokens` defines this representation exactly. Analysis uses periodic extension within each complete window, three levels with full-length coefficients, details finest first then approximation. The short synthesis filters use zero extension at window ends. Mixing coefficients are constant within a patch. Normalization subtracts that token's sample mean and divides by the square root of its population variance plus 1e-6. There is no clean-view information in these inputs.

Let Y denote the clean EEG on the master clock. In windows 0 through 11 all electrodes are synchronous. In subsequent windows rows c below floor(2C/3) stay synchronous. Each other row has its own unknown real delay h (in samples) in [-D,D], D=floor(f/24), constant across that window's eight packets. Zero is allowed. Synchronous rows have h=0. Before noise, contact faults and packet loss, received sample n measures Y at index min(T-1,max(0,n-h)). For noninteger indices use linear interpolation between the two enclosing master samples. There is no circular clock shift. Delays can change at every restart. The desired output always covers all T master samples. Packet labels and quality scores always use received indices, even if the signal crosses a packet boundary.

## Signal and fault envelope

The clean target combines a small number (5–7) of spatially distributed, time-varying generators observed through a fixed instantaneous volume conductor with local, electrode-specific activity. Both parts belong in the reconstruction. Expect colored backgrounds, intermittent oscillations, changing envelopes, and transient spindle-like activity. Most physiological energy is below 40 Hz. Local activity has RMS 0.08–0.15. Each session has independent white instrument noise with standard deviation 0.13–0.21. It is excluded from Y. There are no labeled clean calibration samples. Synchronous windows also suffer noise, packet loss and contact faults.

Between one fifth and two fifths of the rows at a packet time are unavailable and another 10–25% of all rows have hidden contact contamination. Losses and bad contacts can persist for multiple packets. Disjoint sets M and F denote missing and faulty packets. Remaining packets G have instrument noise only in addition to their clock offsets. Faults include drift, contact steps, pops, line pickup, muscle-like bursts, overlapping rhythmic interference, noise and severe attenuation. Additive artifacts span roughly 0.25–3 units RMS. For attenuation the artifact is the change to the delayed clean potential. All faults act on the received clock. No IDs or fault labels are provided.

## Outputs and hard checks

Return three finite NumPy arrays, each float32 or float64.

* `y` has shape [B,C,T] and estimates Y, including unavailable and contaminated regions. Every sample must be within [-10,10].
* `q` has shape [B,C,8] and estimates contact reliability. Require 0 ≤ q ≤ 1 and exactly zero on M. On received packets the target Q is 1/(1+(RMS(A)/0.55)^2), where A is that packet's hidden additive artifact vector, before instrument noise, zero on G. Delay alone does not reduce reliability. This score concerns the original contact, regardless of how well the output has been restored.

* `h_est` has shape [B,C] and estimates h in samples, signed as in the acquisition convention. It must be exactly zero on all synchronous rows and windows and within [−D,D] everywhere. Return estimates even for sparsely received rows.

Return the tuple `(y, q, h_est)`. An unchanged starter, a changed frozen prefix, a failed call, invalid output or any missed limit gives reward 0.0. Meeting all requirements gives 1.0. No partial credit.

## Quantitative locks

Reshape signals to [B,C,8,L] in channel-major order. RMS means the square root of the unweighted mean of squares over all selected scalar values together. Set E=y−Y. For scoring, M, F and G index nominal patches directly in both arrays. No shifting, realignment, detrending or scaling of predictions is done by the grader. S is the subset of G in windows b≥12 and rows c≥floor(2C/3), including zero-delay draws. All selections are nonempty.

1. Gap is RMS of E on M.
2. Fault is RMS of E on F.
3. Intact is mean squared E on S divided by `σ²·80/f + (a/2)²`. Here σ is the session's instrument noise standard deviation and a the RMS of its clean local component. These hidden phantom parameters set a reference power for each route, allowing for white noise in a 40 Hz passband and half the local component's amplitude. No filtering is applied to E.
4. Clock is the mean of min(5,1000·abs(h_est−h)/f) in milliseconds over window-row pairs with b≥12, c≥floor(2C/3) and at least four received packets (including faults). Each eligible pair contributes once.
5. Shape is RMS of the difference between `Mixer(f).tokens(y)` and `Mixer(f).tokens(Y)` on M union F. Compute each representation on the whole aligned window before selection. Use the supplied frozen float32 operator independently on each view, after converting the waveform to float32.
6. Trust is the sum of abs(q−Q) over F union G divided by the number of packets in F alone. This counts errors on good contacts even in sessions with few faults.

The verifier uses float32 clean waveform targets and float64 error reductions. Each of 12 regimes averages the six session metrics separately over two independent subjects. The pooled score for each column is its arithmetic mean over the 12 regimes. The regime ceiling applies separately to every regime. All limits are inclusive, with no rounding, ranking, tie breaking or exemptions.

| Maximum | Gap | Fault | Intact | Clock (ms) | Shape | Trust |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.224 | 0.230 | 1.195 | 0.455 | 0.286 | 0.0295 |
| Each regime | 0.265 | 0.265 | 1.48 | 0.625 | 0.357 | 0.042 |
