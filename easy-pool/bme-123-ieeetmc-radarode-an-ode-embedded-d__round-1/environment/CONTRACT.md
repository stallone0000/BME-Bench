# Streaming chest phantom

## Session protocol

One session consists of four consecutive acquisition epochs numbered 0–3. Each contains 12 complete driven beats. All signals are sampled at 200 Hz. Time coordinates are zero-based sample indices, including fractional positions. A sample is 5 ms. Displacement is in µm.

The verifier creates a fresh pair of PyTorch modules per session, in evaluation mode. For each epoch it calls the following under `torch.no_grad()` on the **same two instances**.

```python
features = decoder(radar, quiet, kernel, count)
beats = estimator(features)
```

* `decoder` is `nets.decoder.CNNLSTMDecoder`. Its output is your in-memory representation of the epoch.
* `estimator` is `nets.ODE_solver.ECGParameterEstimator`. Return a plain NumPy float64 ndarray of shape `(count, 3)`, one finite row `[r, s, d]` per beat, in order. The R anchor r is local to the epoch, `0 <= r < N`. The dimensionless contraction and duration controls s and d must each be in [−1, 1].
* The whole current epoch is available. The verifier copies your output before supplying any data from the next epoch. No later revisions or future epochs are available. State may persist within the session. No communication between sessions is allowed.

| Argument | Type or shape | Meaning |
|---|---|---|
| radar | (50, N) | Driven displacement at 50 spatial points, time last |
| quiet | (50, 1600) | Separate calibration recording for the epoch, with no driven beats and two pilot pulses |
| kernel | (2, 2, 50, 65) | Session reference responses indexed by vibration, coefficient, receiver and tap |
| count | Python int | Beat count for this epoch |

All three input arrays are finite NumPy float64. Channel order is fixed within the session. The calibration recording has its own time origin and consumes no time on the driven clock. Epochs on that clock concatenate without gaps. The first true r in an epoch is in [90, 135] and N minus the last true r is in [125, 160]. Within an epoch true R intervals are in [108, 235]. Across a boundary the interval includes both adjacent margins.

## Receiver calibration

Receiver i belongs to bank `floor(i/10)`. Reference taps K cover lags −32 through +32 with zero endpoints and zero outside that range. For zero-based vibration b and bank j the active response at tap t of **either** coefficient is

```
H[b,m,i,t] = G[b,j] * (K[b,m,i,t] + F[b,j]*(K[b,m,i,t-1] - K[b,m,i,t+1])/2)
```

K is `kernel`. The gain G is in [0.68, 1.32] and the signed delay coefficient F is in [−0.72, 0.72]. Evaluate H only at tap indices 0–64 and use zero outside, even at the shifted boundaries. G and F can differ by vibration and bank. At the start of each epoch the following banks receive new unknown settings, fixed for that epoch. All other banks retain both settings exactly.

| Epoch | Switched banks |
|---|---|
| 0 | 0, 1, 2, 3, 4 |
| 1 | 0, 2 |
| 2 | 1, 3 |
| 3 | 0, 4 |

Only switched banks receive pilots. At integer center 1280 the pilot is `1.2*(H[0,0]+H[1,0])`. At 1480 it is `1.2*(H[0,0]-H[1,0])`. Each is added over the full 65 taps with tap index 32 at its center. All receivers also observe background throughout quiet, including at pilot times. Each pilot window can have additional independent Gaussian interference on up to nine receivers, standard deviation 4–8 µm for all 65 samples of the window. The affected receivers can differ between pulses.

## Mechanical memory and driven signal

The phantom's two dimensionless load states L and U start at zero **once per session**. The following equations use the states immediately before each beat. The true controls have slow and beat-to-beat variation, which can include alternating contractions. The unknown common coupling g is in [0.85, 1.22] per beat. The unknown orientation p is shared by the two driven vibrations of a beat. Each epoch starts at a new setting in [−1, 1] that may jump at the boundary. For each later beat, add an irregular increment in [−0.29, 0.29] to the previous p and clip to [−1, 1]. Increments may reverse sign on consecutive beats. There is no periodicity or higher-order smoothness requirement.

```
A  = 0.60*s + 0.30*L + 0.10*U
B  = 0.65*d + 0.23*U - 0.12*L
c0 = r + 15 - 5*s + 2*d + 4*L - 3*U
c1 = c0 + 56 + 12*B - 5*A
a0 = g*(1 + 0.36*A)
a1 = 0.70*g*(1 - 0.36*A)
```

Vibration b contributes `ab*(H[b,0] + p*H[b,1])` centered at cb. For a center `j+f` with integer j and `0 <= f < 1`, add the response at integer centers j and j+1 with weights 1−f and f. Index 32 coincides with the integer center. All contributions add linearly with zero extension and no wraparound. Only epoch indices 0 through N−1 are recorded.

Each primary may also have one reflected vibration 0, centered 43–68 samples after c0. It has its own absolute multiplier in [0.32, 0.82] and orientation in [−1, 1], with the same H and fractional rule. Its multiplier replaces a0 and its orientation is exempt from the increment bound. It can overlap vibration 1. It has no electrical trigger and causes no state update.

After each driven beat the true states advance once, including after the last beat of each epoch.

```
L_next = 0.78*L + 0.22*s
U_next = 0.61*U + 0.39*d
```

## Signal envelope

The nominal reference packet K[b,0] has Euclidean norm 71–76 µm across taps and channels. Each underlying mode uses channel-specific Gaussian-windowed cosines, frequency 0.43–0.86 radians per sample, Gaussian width 5–9 samples, with varying phase and signed amplitude. Each nominal packet combines a unit mode plus 0.55 times a common unit mode before scaling to its nominal norm. K[b,1] is a signed multiple of K[b,0] of magnitude 0.33–0.52 plus another mode of norm 46% of the nominal norm. Signs are opposite for the two vibrations.

Driven and calibration backgrounds in the same epoch have the same receiver noise scales and four spatial motion loadings. These can change at every boundary. The additive background consists of the following independent sources.

* White Gaussian receiver noise with channel standard deviations drawn independently and uniformly on [0.38, 2.59] µm per receiver and epoch.
* Four independent standard Gaussian white time series smoothed independently on each recording with a normalized discrete Gaussian of standard deviation 1.5 samples (radius 6, half-sample symmetric reflection at both ends), multiplied by varying envelopes in [0.55, 5.2] µm, then mixed with fixed standard-normal channel loadings.
* A residual sinusoid at 0.005–0.014 radians per sample with independent Gaussian channel amplitudes of standard deviation 0.25–2 µm.

Driven data can also include up to 11 additive bursts per epoch. Each covers 41 samples on four receivers with independent Gaussian noise of standard deviation 3–6 µm. Bursts can overlap packets. Gaussian ranges describe scale parameters, without clipping the draws. The exact combinations and realizations of disturbances are withheld.

## Electrical readout

The verifier adds the sum of earlier epoch lengths to each local r, then renders all 48 ordered rows on the concatenated driven clock. Estimated and true sessions are rendered independently. No alignment, peak rematching, amplitude rescaling or beat rejection is applied.

The supplied `nets/readout.py`, `nets/ODE_solver.py` above the edit marker, `nets/equations.py` and `nets/ode_params.py` specify the numerical operations and precision. Their definitions are authoritative. For each row the P, Q, R, S and T triples below give relative changes to the default amplitude, width and angle. Multiply the defaults elementwise by one plus these changes.

```
P  (0.18*s,          0,        0)
Q  (0.15*s-0.08*d,   0,        0)
R  (0.21*s,          0.055*d,  0)
S  (0.12*s+0.09*d,   0,        0)
T  (0.34*s-0.16*d,   0.09*d,   0.11*d-0.035*s)
```

The float32 oscillator starts at the supplied initial values and advances 199 Euler steps of 1/200. The phase differences use signed remainder modulo 2π. For each voltage trajectory z, define `u=i/199` at index i. The normalized cycle in mV is `Z[i]=1.32*(z[i]-(1-u)*z[0]-u*z[199])*min(1,20*u,20*(1-u))` with the endpoint correction in float64. The grader batches independent trajectories using `cycles`.

For each row the span is the average of the preceding and following R intervals, duplicating the one available interval at the two session ends. Let m index the first maximum of Z. Index i lies at time `r + (i-m)*span/200` on the session clock. T is the time of the first maximum among indices 120 through 199 inclusive. The waveform W on indices 0 through the sum of epoch lengths minus one is the sum of linearly interpolated cycles at integer session samples with zero outside each cycle. These operations are defined in `assemble`.

## Implementation and execution

Implement both forward methods in `/workspace/nets/decoder.py` and `/workspace/nets/ODE_solver.py`. You may add imports and helpers below the respective `# EDIT BELOW` lines. Preserve every byte up to and including each marker line. The other supplied Python modules under `nets` must remain unchanged. Each supplied module must be a regular file of at most 1 MiB. Only those named modules are staged. The verifier ignores extra files and standalone predictions and uses its own copy of the readout.

Use deterministic offline computation on the current session only. Use the installed Python, NumPy, SciPy and PyTorch stack. No file I/O beyond importing installed libraries and the staged modules, grader inspection, runtime modification, subprocesses, networking or external services. Each session runs in a fresh restricted CPU child with single-thread math and a peak resident memory requirement strictly below 3 GiB. The container has two CPUs, 4096 MiB memory and no GPU. The verifier has a 600 s budget with a 580 s watchdog on grading. Execution failure, timeout or incomplete output earns zero. There is no speed score.

Run `python3 smoke.py` from `/workspace` for an interface check. It uses one arbitrary noise input with count 4 and checks shape, type and finiteness only. It is unscored.

## Binary acceptance

There are 160 sessions in four disjoint families of 40 each. Row matching is ordinal. Every adjacent pair of estimated R anchors must be separated by at least 450 ms, including across epoch boundaries. The six errors below are computed separately per session. Δ means estimate minus truth, diff takes successive differences along the full session and mean includes all entries in its argument.

| Axis | Session error |
|---|---|
| R (ms) | `5 * mean(abs(Δr))` |
| RR (ms) | `5 * mean(abs(diff(Δr)))` |
| T (ms) | `5 * mean(abs(ΔT))` |
| Wave (mV) | `sqrt(mean((ΔW)**2))` |
| Cycle (mV) | `sqrt(mean((ΔZ)**2))` over 48 × 200 samples |
| Peak (fraction) | Mean of the eight largest values of `abs(max_i(Z_est)/max_i(Z_true) - 1)` among the 48 beats. Each maximum uses all 200 cycle samples. Count ties with multiplicity |

For each axis take the arithmetic mean of session errors over the indicated sessions. The first four regimes are the families. Eight additional regimes overlap them and test two receiver interference levels, two pacing profiles and all four combinations. Each 40-session family contains 16 Fast and 24 Long sessions, split evenly between Sparse and Dense interference (8 Fast sparse, 8 Fast dense, 12 Long sparse and 12 Long dense per family; 80 Sparse, 80 Dense, 64 Fast and 96 Long overall). Fast sessions draw within-epoch R intervals from [108, 148] samples and Long sessions from [157, 235] samples. Sparse sessions add 0–3 interfering receivers per pilot window and 1–4 driven bursts per epoch; Dense sessions add 6–9 interfering receivers per pilot window and 8–11 driven bursts per epoch. Across the four families, Recovery ramps within-epoch intervals monotonically with a decaying transient, Alternans drives alternating contractions with alternating intervals at the lower pacing bound (108 samples for Fast, 158 for Long), Reflection applies delayed returns to most beats (about 80–90%), and Reposition reverses orientation near ±1 across epoch boundaries while exercising gain and delay endpoints on switched banks. Membership is fixed by the acquisition design, independent of predictions. Pooled counts every session once. The following are inclusive upper limits on unrounded means.

| Regime | R | RR | T | Wave | Cycle | Peak |
|---|---:|---:|---:|---:|---:|---:|
| Recovery | 1.796 | 2.687 | 2.112 | 0.02495 | 0.005304 | 0.04878 |
| Alternans | 1.818 | 2.723 | 2.104 | 0.02734 | 0.005352 | 0.04925 |
| Reflection | 1.825 | 2.737 | 2.147 | 0.02515 | 0.005398 | 0.0497 |
| Reposition | 1.725 | 2.605 | 2.019 | 0.02375 | 0.005082 | 0.04665 |
| Sparse | 1.79 | 2.689 | 2.094 | 0.02527 | 0.005261 | 0.04839 |
| Dense | 1.792 | 2.687 | 2.097 | 0.02532 | 0.005307 | 0.0488 |
| Fast | 1.792 | 2.688 | 2.029 | 0.03089 | 0.005298 | 0.04868 |
| Long | 1.791 | 2.688 | 2.14 | 0.02156 | 0.005275 | 0.04854 |
| Fast sparse | 1.794 | 2.687 | 2.023 | 0.03094 | 0.005282 | 0.04845 |
| Fast dense | 1.789 | 2.689 | 2.036 | 0.03084 | 0.005313 | 0.04891 |
| Long sparse | 1.787 | 2.689 | 2.142 | 0.02149 | 0.005248 | 0.04834 |
| Long dense | 1.794 | 2.686 | 2.137 | 0.02164 | 0.005302 | 0.04873 |
| Pooled | 1.791 | 2.688 | 2.095 | 0.0253 | 0.005284 | 0.04859 |

Reward is 1.0 only if source integrity, the interface and coordinate requirements for every epoch, all separation checks and all 78 error limits pass. Otherwise reward is 0.0. Missing or invalid predictions fail their session and all aggregates that require it. No partial mean is accepted.
