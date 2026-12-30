# Reconstruction interface

Work in `/workspace`. In `spatial.py`, replace the code **below** the indented `# Extension point` line inside `SpatialLearner`. Keep that line and the bytes through it unchanged. You may add class methods there and import your own Python modules in this directory from inside the methods. Keep `channels.py` and `window.py` byte-identical. These three frozen portions are checked. No other entry point is used. The installed CPU libraries include NumPy, SciPy and PyTorch.

One fresh float64 CPU model is supplied per window, with gradients off. The same Python process handles many independent windows. Use only the current inputs, model calibration and your code. Treat inputs and model state as read-only. Do not access tests, other processes or external data, change the runner, or communicate between cases. Outputs must be deterministic, finite, native NumPy float64 arrays (plain ndarray). No files are required.

## Calibration

`adjoint(self, channel_idx, region_idx) -> fields`

* Both arguments are length C CPU torch.int64 vectors. Electrode IDs are unique, one-based indices in `channels.predefined_channels`, in acquisition order. Region labels use 1 through 24, with 0 for ungrouped midline leads. Regions can be absent. There is at least one grouped lead. The supplied IDs already resolve all montage correspondences.
* There are eight columns in each of the two calibrated banks. Columns 0–3 are shared across protocol types. Columns 4–7 belong to the active protocol, one of affective, motor or residual. Only that pair is loaded. Preserve order, scale and sign. The cue does not have to be inferred.
* Return a dimensionless array of shape (C, 8). For every C-vector v, `fields.T @ v` must equal the **sum** of the two eight-vectors immediately before their respective activations in the supplied spatial forward operator on v (batch, feature and time dimensions all 1). Its region means are over the retained montage, independent of packet availability. The grader compares all entries against the linear response on the electrode basis, with maximum absolute error at most 1e-10. No nonlinear activation belongs to this correspondence.

## Recording

`recover(self, eeg, visible, fields, dynamics, sigma) -> modes`

All arguments are NumPy float64 except the Boolean mask. The third argument is your returned map. A graded clip has 30–48 leads, T = 2000 samples and P = T/20 frames. The short smoke example uses T = 80. Time index t starts at 0, clock t/200 seconds, all leads simultaneous. Frame j covers samples [20j, 20j+20) for j = 0 through P−1. All amplitudes below are in µV. Return (8, T) estimates of the latent mode traces Z, in calibration order, on this exact clock. All frames of this window are available. There is no streaming latency constraint, lookahead into another window, wrap, resampling, delay correction or padding.

* `visible[C,P]` is true for received packets. Approximately half the leads are received each frame, with coverage varying over the scalp and time. `eeg[C,T]` is exactly zero in omitted packets. A received zero is data. The truth spans **all** C leads for the full clip, including missing packets. Electrodes absent from the montage do not enter any score.
* `dynamics[3,8,T]` contains the calibrated conditional dynamics of each underlying mode. Given its preceding two samples, Z[k,t] has mean `dynamics[0,k,t]*Z[k,t-1] + dynamics[1,k,t]*Z[k,t-2]` and standard deviation `dynamics[2,k,t]` in µV. The innovations are independent Gaussian across modes and time. Z[k,−2] and Z[k,−1] are exactly zero. Coefficients describe narrowband oscillations with varying frequencies and envelopes. The final sample has no following constraint.
* Shared and selected scalp fields are S = fields[:, :4] @ Z[:4] and D = fields[:, 4:] @ Z[4:]. The target X = S + D is the calibrated, reference-free potential. No extra spatial centering or trace normalization is part of the target.
* An unknown additive reference r[t] is common to all leads. It can include low-frequency colored drift, blink-like excursions and 50 or 60 Hz pickup. The underlying device reading in frame j is `g[c,j]*(X[c,t]+r[t])`. Gain is constant within each frame and affine over the window, `g[c,j] = 1 + u[c] + v[c]*(2*j/(P-1)-1)`. Each of u and v sums to zero over **all C** retained leads. Both coefficient magnitudes are below 0.5 and gains are positive. The two vectors are fixed within the window and unknown.
* A minority of received lead-frames have unflagged contact faults. A fault affects a whole packet and can add a decaying offset, attenuate the reading or mix it with another simultaneous device channel. Faults include excess broadband noise. The contact state can change independently at packet boundaries. Finally independent zero-mean Gaussian readout noise with positive per-lead standard deviation `sigma[C]` is added to received samples. No noise is present in the targets. These are statistical estimation goals. Exact artifact realizations and their prevalence are withheld.

## Acceptance

Each mode and each entry of the predicted S, D and X must have absolute value at most 1000 µV. All shape, type, finiteness, calibration and range checks apply on every call. There is no postprocessing, phase matching, sign matching, clipping, time shifting or removal of startup transients by the grader.

The following are **per-window squared losses**. A mean without an axis specified includes every array element. Hats denote corresponding quantities built from the returned modes. E = X̂ − X.

1. **Combined** is mean of w[c] E[c,t]². The priority m is `window.layout`'s third return in acquisition order. For affective recordings it is one for names containing F, T or C, zero otherwise. For motor it is one for names containing C or P except FP1, FPZ and FP2, zero otherwise. For residual it is one everywhere. w = 0.5 + 1/(1 + exp(−8(m−0.5))). The divisor is C times T, irrespective of weight sum.
2. **Shared** is mean of (Ŝ − S)².
3. **Selected** is mean of (D̂ − D)².
4. **Increment** is mean of (E[:,1:] − E[:,:−1])². Include adjacent samples across frame boundaries, with exactly T−1 differences per lead. No sample-rate factor.
5. **Features** is mean of (F(X̂) − F(X))². F(Y) is the frozen `SpatialLearner.forward` on `Y[None,None,:,:]/100` with this window's banks, IDs and regions. Include both sets of eight outputs, including their GELU and group normalization with default affine parameters. Each input is normalized separately. The division converts to units of 0.1 mV.

For each axis take the square root of the arithmetic mean of window losses within each of 12 regimes. Pooled scores likewise take the square root after averaging losses over all 432 windows (36 per regime). Each window has equal weight. The worst score is the maximum of the 12 regime scores on that axis, independent of where other maxima occur. The two branch voltages share one worst-case ceiling on the maximum across both branches and all regimes. Each branch must individually meet it in every regime. All comparisons are inclusive on unrounded float64 values. Ties have no effect.

| Axis | Unit | Pooled ceiling | Ceiling in every regime |
| --- | --- | ---: | ---: |
| Combined | µV | 1.38 | 1.79 |
| Shared | µV | 1.11 | 1.395 |
| Selected | µV | 1.19 | 1.395 |
| Increment | µV per sample | 0.86 | 0.98 |
| Features | dimensionless | 0.099 | 0.129 |

Reward is 1 only if every check and all listed limits pass, otherwise 0. The entire grading program has a 580 s guard within the 600 s verifier allocation. Use at most two CPU cores and stay within 3 GiB combined process memory. No GPU or network access is needed. Running `python3 smoke.py` checks the interface on a short artificial input only. It does not estimate these scores.
