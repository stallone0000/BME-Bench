# Reconstruction interface

Work in `/workspace`. In `spatial.py`, replace the code **below** the indented `# Extension point` line inside `SpatialLearner`. Keep that line and the bytes through it unchanged. You may add class methods there and import your own Python modules in this directory from inside the methods. Keep `channels.py` and `window.py` byte-identical. These three frozen portions are checked. No other entry point is used. The installed CPU libraries include NumPy, SciPy and PyTorch.

A fresh float64 CPU model in evaluation mode with gradients off is supplied per session. The same process handles many independent sessions. Use only the current calibration, your code and the frames delivered so far in that session. Treat all arguments, parameters, buffers and frozen behavior as read-only. You may keep private session state in ordinary attributes on this instance. Do not use data from other sessions, access tests, inspect the calling process or other processes, change the runner or use external data. Use a single process. All returns must be deterministic, finite, native NumPy float64 arrays (plain ndarray).

## Calibration

`adjoint(self, channel_idx, region_idx) -> fields`

* Both arguments are length C CPU torch.int64 vectors. Electrode IDs are unique, one-based indices in `channels.predefined_channels`, in acquisition order. Region labels use 1 through 24, with 0 for ungrouped midline leads. Regions can be absent. There is at least one grouped lead. The supplied IDs already resolve all montage correspondences.
* There are eight columns in each of the two calibrated banks. Columns 0–3 are shared across protocol types. Columns 4–7 belong to the active protocol, one of affective, motor or residual. Only that pair is loaded. Preserve order, scale and sign. The cue does not have to be inferred.
* Return a dimensionless array of shape (C, 8). For every C-vector v, `fields.T @ v` must equal the **sum** of the two eight-vectors immediately before their respective activations in the supplied spatial forward operator on v (batch, feature and time dimensions all 1). Its region means are over the retained montage, independent of packet availability. The grader compares all entries against the linear response on the electrode basis, with maximum absolute error at most 1e-10. No nonlinear activation belongs to this correspondence.

The bank tensors on the model are authoritative. The channel and region vectors follow `window.layout`. Calibration-only checks include rescaled banks, uneven groups and subsets up to all 60 leads. Each scored session starts with one adjoint call. The banks, montage, cue and readout noise scales then stay fixed.

## Clock and delivery

`recover(self, eeg, visible, fields, dynamics, sigma) -> modes`

A session spans T = 2000 samples at 200 Hz. The first source sample is at time zero. Calls arrive in order on the same instance, one complete frame per call. Frame j = 0,…,99 contains columns n = 0,…,19 corresponding to global samples t = 20j+n. The entire frame is available on arrival. Zero lookahead beyond this frame is permitted. The runner copies your output immediately and never accepts revisions. You may see a shorter prefix for interface and replay checks. There is no end marker, padding, wrapping or future calibration schedule.

* `eeg[C,20]` contains received device voltages. `visible[C,1]` is Boolean, true for received lead packets. Omitted rows are exactly zero. Received zeros are data. During link startup the first five frames have 8, 10, 12, 14 and 16 received leads respectively. After that roughly half the retained leads transmit per frame, with a minimum of eight. Coverage differences between leads persist over time.
* `fields[C,8]` contains your adjoint result. `dynamics[3,8,20]` contains the current source parameters. `sigma[C]` contains the positive readout standard deviations. These positional arrays use NumPy float64 except for the Boolean mask. All may be non-writeable. Scored sessions use 32–48 distinct retained leads in acquisition order.
* Return shape (8,20) on the **source** clock, with rows in calibration column order. Return a value even at the right edge where delays can hide part of the source signal. The result is scored at the stated time without alignment or trimming.

Before each recover call the runner sets the read-only tuple `self.front_end = (neg, fraction, rate, L, P, sd)`. Do not replace it. Array entries are in retained acquisition order and may be non-writeable. Only current settings are delivered. The tuple is absent during calibration.

| Item | Type and shape | Meaning |
| --- | --- | --- |
| neg | NumPy int64 (C,) | Negative input for each lane, **zero-based row** in the retained montage, distinct from its positive input c |
| fraction | NumPy float64 (C,) | Negative input weight, zero or in [0.6,1] |
| rate | NumPy float64 (C,) | DC feedback coefficient in [0.11,0.44] |
| L | NumPy float64 (C,3) | Fixed dimensionless cable pickup map in electronics lane order |
| P | NumPy float64 (C,3) | Fixed dimensionless rebound map in physical electrode order |
| sd | Python float | Current standard deviation of each of three mechanical drive components, in µV, in [3,7] or [9,16] |

The crossbar configuration (neg, fraction, rate) can change abruptly at any frame boundary. It is a permutation of negative contacts with individually weighted returns. A zero weight leaves a single-ended channel. A negative contact can contribute even when its own packet is lost. Channel c always transmits on lane c. A switch leaves every stored state in its original order. The maps can overlap neural topographies, especially P. They are supplied in full. The mechanical drives themselves are hidden.

## Signal and instrumentation

All potentials, offsets, mode amplitudes and noise standard deviations are in µV. All Gaussian disturbances below are independent across their indicated indices unless coupled by an equation. All sample delays are in samples at 200 Hz. Indices start at zero except electrode and nonzero region IDs.

1. Source mode k obeys
   `Z[k,t] = dynamics[0,k,n]*Z[k,t-1] + dynamics[1,k,n]*Z[k,t-2] + dynamics[2,k,n]*epsilon[k,t]`,
   where epsilon is standard normal and the third plane is positive. Prehistory Z[:,−2] and Z[:,−1] is zero. Oscillations vary in frequency and strength, spanning slow activity through beta. The recurrence continues through frame boundaries and packet losses.
2. With the true fields A, the shared scalp contribution is `S = A[:,:4] @ Z[:4]`, the selected contribution is `D = A[:,4:] @ Z[4:]` and the desired reference-free signal is `X = S + D`. No centering or channel normalization is applied.
3. A common reference r is the sum of colored drift and blink-like excursions. Drift starts with zero prehistory and has coefficients 1.85 and −0.855 on lags 1 and 2, respectively, with Gaussian innovation SD 0.72–0.95. Excursions are signed Gaussian pulses of 0.08–0.18 s time SD and peak magnitude about 29–105. A calibrated test excitation runs continuously, including before startup.
   `p[t] = 22*cos(2π*50*t/200) + 18*sin(2π*80*t/200)`.

### Mechanical pickup and DC feedback

Write `j` for the current frame. The two hidden three-vectors `m[j]` and `h[j]` are in equivalent input µV. At each frame a fresh independent mechanical drive has components `m[j][k] ~ Normal(0, sd²)`. The delayed contact response obeys
`h[0] = 0` and `h[j+1] = 0.48 h[j] + m[j] + xi[j]`, with independent Gaussian components of xi of mean zero and SD 0.55. The same drive produces a direct electrical transient in that frame.

The rebound waveform is `q[n] = sin(π n / 17)²` for n = 0,…,17 and zero for n = 18,19. For each nonnegative sample t = 20j+n, the buffered potential is
`Y[:,t] = X[:,t] + (P @ h[j]) q[n]`.
Set Y and r to zero for t = −2,−1. For any buffer time s used in frame j, define

```
W_j[c,s] = Y[c,s] - fraction[c] * Y[neg[c],s] + r[s]
U_j[c,s] = W_j[c,s] + p[s]
```

Use the **current** crossbar even when reading the previous frame's last two samples. The common reference and pilot enter once, downstream of differencing.

Each lane has hidden gain g, delay d and DC offset b, all constant within a frame. Suppress the c,j indices on these scalars. Let `l = min(1,floor(d))` and `f = d-l`. For t = 20j+n, the fault-free voltage is

```
V[c,t] = g * ((1-f)*U_j[c,t-l] + f*U_j[c,t-l-1]
              + b + (L @ m[j])[c] * exp(-n/8))
```

Thus gain applies to every term. Neither b nor the direct transient passes through the sample delay or negative input. The DC loop samples the undelayed bus before pilot injection, using all 20 samples. Its stored offset at startup has independent zero-mean Gaussian entries with SD 32. At frame end,

```
b[c,j+1] = (1-rate[c])*b[c,j] - rate[c]*mean_n(W_j[c,20j+n]) + eta[c,j]
```

Here eta is zero-mean Gaussian with session SD in [0.64,0.95]. This update uses the ending frame's settings. All states evolve on all lanes, even through packet loss, contact faults and changes of reference. The target always excludes mechanical pickup, reference, feedback offsets and pilot.

### Clocks and transmission

Initial gains and delays are independent uniform draws on [0.72,1.28] and [0.05,1.95]. For each subsequent frame add independent zero-mean Gaussian steps of SD 0.005 and 0.009 respectively, clipping to [0.65,1.35] and [0,2]. At several unannounced frame boundaries a resynchronization replaces both values for about a third of the montage with new initial draws. The stored DC offset and mechanical state persist through resynchronization.

Up to one fifth of received packets in a frame can have unflagged contact faults. Each affected row undergoes one of three changes to V. A signed transient adds `a*exp(-n/h)` with |a| in [25,65] and h in [4,14]. Attenuation multiplies V by a factor in [0.12,0.48]. Bridging substitutes `(1-u)*V[c,t] + u*V[other,t]` for another distinct retained lead and u in [0.35,0.75]. The other voltage is clean and simultaneous, even if omitted from transmission. Parameters are fixed for the packet. Each faulty packet also receives independent white Gaussian noise of SD 5–10. Finally every received sample has independent zero-mean Gaussian readout noise of SD `sigma[c]` (0.8–1.85). Faults affect the transmitted data only. None of these instrumentation effects enter the targets.

These are statistical recovery goals. Realizations, exact mixture of recording conditions and seeds are withheld. The model supplies the actual spatial banks for each session. For scale, the fine maps combine broad scalp patterns and local variation with per-column SD 0.46 over the 60-lead template. Regional weights are drawn at SD 0.68 before grouping. The selected bank can overlap the shared patterns. Typical unmodulated source SDs are 7.0 and 7.6 for the two branches, with a factor of 1.55 on the slowest mode in each. The envelope and frequencies change smoothly within a session, with frequencies typically between 0.6 and 23 Hz. The supplied dynamics determine the actual conditional distribution. Only the current frame of dynamics is given on each call.

## Acceptance

All shape, type, calibration, finiteness and read-only checks apply on every call. The absolute value of every output mode and every entry of the predicted S, D and X must be at most 1000 µV. Prefix replay on fresh models with another session in between must agree within maximum absolute difference 1e-9 µV. Replay may include received samples set to zero, and an arbitrary change to later voltages and crossbar or drive metadata must leave the common prefix unchanged within the same tolerance. Only interface, determinism and range checks apply to this replay.

Concatenate the 100 committed outputs in time order. Hats denote signals built from those modes and the true fields. Let E = X̂ − X. A mean covers every entry of its operand. All retained leads count, including missing or faulty packets. There is no grading adjustment for scale, phase, sign, startup, discontinuities or delay.

The six per-session squared losses are defined below.

1. **Combined** is the mean of w[c] E[c,t]² over C×T entries. Priority m is the third result of `window.layout` in acquisition order. For affective recordings it is one for names containing F, T or C. For motor it is one for names containing C or P except FP1, FPZ and FP2. Otherwise it is zero for those protocols. For residual it is one everywhere. The weight is `w = 0.5 + 1/(1+exp(-8*(m-0.5)))`. The divisor is independent of the weight sum.
2. **Slow** measures both branches over nonoverlapping 400 ms intervals. Define B(Y)[c,k] as the arithmetic mean of Y[c,80k:80k+80] for k = 0,…,24. The loss is `(mean(B(Ŝ − S)²) + mean(B(D̂ − D)²))/2`. Square after averaging each branch separately.
3. **Rebound** measures spurious or missing protocol activity with the temporal shape of the mechanical response. Let `u = q - mean(q)` across the 20 samples. For every lead and frame compute `sum_n(u[n]*(D̂ − D)[c,20j+n]) / sum_n(u[n]²)`. The loss is the mean square of these C×100 amplitudes, including startup and quiet periods. Use the original source clock.
4. **Increment** is the mean of `(E[:,1:] - E[:,:-1])²`, including all T−1 differences per lead. No sample-rate multiplier applies.
5. **Features** is the equally weighted average over Y in {X,S,D} of the mean of `(F(Ŷ) - F(Y))²`. F(Y) is the frozen `SpatialLearner.forward` on `Y[None,None,:,:]/100` with this session's banks, IDs and regions. Use the complete ten seconds, both sets of eight outputs, GELU and group normalization with default affine parameters. Each input is normalized separately. The division converts to units of 0.1 mV.
6. **Seam** is the mean of `(E[:,20*j] - E[:,20*j-1])²` over all leads and the 99 frame transitions j = 1,…,99. This isolates jumps at packet handoff.

There are 12 regimes with 20 sessions per regime, four regimes for each protocol. For each axis take the square root after averaging the squared losses of the 20 sessions within a regime. Pooled scores likewise take the square root after averaging losses over all 240 sessions. Sessions have equal weight. The worst score for each axis is the maximum of its 12 regime scores, independently of other axes. Ties have no effect. All limits are inclusive, compared before rounding in float64.

| Axis | Unit | Pooled ceiling | Ceiling in every regime |
| --- | --- | ---: | ---: |
| Combined | µV | 2.28 | 2.62 |
| Slow | µV | 0.92 | 1.052 |
| Rebound | µV | 1.58 | 1.72 |
| Increment | µV per sample | 0.865 | 0.925 |
| Features | dimensionless | 0.158 | 0.169 |
| Seam | µV per sample | 0.795 | 0.852 |

Reward is 1 only if every check and every limit passes, otherwise 0. A regime may stop early if all six ceilings would still be exceeded even with zero loss on all its remaining sessions. In that case the reported aggregate scores are lower bounds.

Work offline on at most two CPU cores with a peak resident set of at most 3072 MiB for the grading process including the model. No GPU is available. The whole grading program has a 580 s guard inside a 600 s verifier allocation. Running `python3 smoke.py` checks just the interface on two artificial frames.
