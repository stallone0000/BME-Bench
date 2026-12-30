# Causal walking replay contract

## Submission and execution

Replace the lines between the existing `# BEGIN EDIT` and `# END EDIT` markers in `graph.py` and `trajectory.py`. Preserve the markers and all text outside them, including indentation. Indent every nonblank line inside by at least eight spaces. Nested helpers and local imports are allowed. Only these two Python modules are copied into fresh working directories. Only the named methods are called. The verifier uses a separate, fixed copy of the graph and scoring code.

Use deterministic CPU computation, two CPU cores and at most 3 GiB total memory. The verifier has 600 seconds for the whole suite, including loading, causality audits and scoring. No network, files for communication, process introspection, access to test material, changes to the fixed modules at runtime, or state carried between calls. Treat all input arrays and the graph object as read-only. The two stages run in separate processes. A single process can serve multiple independent bouts of varying length `N`. Use only the inputs of the current call. Do not encode side information in outputs.

An episode is a single continuous session-specific walking bout. All arrays except the graph object are NumPy `float64`. Every returned array must be a plain finite `float64` `ndarray` of exactly the requested shape. Indices are zero based. Time is axis 0 in sampled arrays. For a graded bout `N = 1100` and row `i` is at `i / 100` seconds, starting at zero. The first and last rows are both scored. All clocks are synchronized, with no delays, warm-up, resampling, phase registration or fitted offsets in scoring. There is no continuity between bouts or between the end and start of one bout. The public `smoke.py` input is short and checks only interface validity and a minimal causality probe.

## Strict causal online streaming requirement

Both stages must operate **strictly causally with zero future lookahead**:

- In `SensorGraph.restore`, output rows `(z[t], d[t])` for every `0 <= t < N` must be deterministic functions only of `eeg[:t+1]` and the static calibration arrays `(xyz, lead, gradient, nuisance, sigma)`.
- In `Trajectory.decode`, output row `a[t]` for every `0 <= t < N` must be a deterministic function only of `tokens[:t+1]` and the static calibration inputs `(graph, lead, atlas)`.

The verifier audits strict causality mechanically on multiple hidden regimes and cut indices `T_cut` using both:

1. **Same-length future perturbation**: rows `[:T_cut]` are bit-identical and rows `[T_cut:]` are replaced by an independent valid continuation.
2. **Prefix truncation**: only rows `[:T_cut]` are passed (`N = T_cut`).

In both probes, every output element on `[:T_cut]` must match the full-bout output within absolute tolerance `1e-9`. Any future lookahead, whole-bout normalization, bidirectional smoothing, backward dynamic programming, or future-dependent clipping fails immediately.

## Acquisition, 3-DOF moving-cap, bridging, and electrode-skin contact model

`SensorGraph.restore(eeg, xyz, lead, gradient, nuisance, sigma)` returns the tuple `(z, d)`.

| Array | Shape | Meaning |
|---|---|---|
| `eeg` | `N × 59` | Observed sensor potentials in µV, rail-clipped at `±65.0 µV`. `NaN` means absent, never a measured zero. |
| `xyz` | `59 × 3` | Nominal electrode locations in mm relative to head centre (radius `~85–95 mm`, neighbor spacing `~20–26 mm`). Axes point right (`x`), anterior (`y`), superior (`z`). |
| `lead` | `59 × 12` | Session calibration, µV per dimensionless source unit, nominal common-average reference (cortical topography scale `~17–19 mm`, column RMS `~0.6–1.4 µV`). |
| `gradient` | `2 × 59 × 12` | Change in `lead` per mm toward the right (`gradient[0]`) and anterior (`gradient[1]`) respectively. |
| `nuisance` | `59 × 8` | Dimensionless sensor maps for additive background and contamination, including common-mode offset. |
| `sigma` | `59` | Nominal positive sensor noise standard deviations in µV (`~0.45–0.90 µV`). |
| `z` | `N × 12` | Estimated clean motor coefficients in the nominal source basis. |
| `d` | `N × 2` | Estimated cap translation in mm, right then anterior, relative to the calibration position. |

The same electrode order applies everywhere. During walking, the cap undergoes **coupled 3-DOF rigid horizontal scalp motion**: translation `d[i] = (d_x[i], d_y[i])` in mm plus an unobserved in-plane cap yaw/twist angle `theta[i]` in radians around the superior head axis (`z`). For row `i` and channel `c` with nominal horizontal coordinates `(x_c, y_c) = (xyz[c, 0], xyz[c, 1])`, the exact local horizontal displacement is

`dx_c[i] = d[i, 0] - theta[i] * y_c`,    `dy_c[i] = d[i, 1] + theta[i] * x_c`

and the noise-free displaced bioelectric potential is

`s_bio[i, c] = ((lead[c] + dx_c[i] * gradient[0, c] + dy_c[i] * gradient[1, c]) @ z[i]) + (nuisance[c] @ b[i])`

where `b[i]` is an unknown 8-vector of time-varying nuisance amplitudes in µV. This coupled 3-DOF displacement model is exact for the phantom even during rapid slip-and-twist jumps. The nominal target motor field is `z @ lead.T`. The common-average reference covers all 59 nominal sites, including missing channels. Nuisance activity includes low-frequency drift, ocular blink volleys, cortical mu/beta rhythms, and gait-harmonic motion artifacts directly correlated with stride phase.

Before amplification, adjacent wet-gel electrodes (`||xyz[c1] - xyz[c2]|| < 30 mm`) may form unmarked resistive conductive sweat/gel bridges over disjoint pairs `(c1, c2)`:

`s_mix[i, c1] = (1 - beta[i, e]) * s_bio[i, c1] + beta[i, e] * s_bio[i, c2]`
`s_mix[i, c2] = (1 - beta[i, e]) * s_bio[i, c2] + beta[i, e] * s_bio[i, c1]`

with unbridged electrodes satisfying `s_mix[i, c] = s_bio[i, c]`. Observed finite entries of `eeg` then pass through the electrode-skin contact model and front-end amplifier ADC saturation rail (`R_clip = 65.0 µV`):

`eeg[i, c] = clip(g[i, c] * s_mix[i, c] + p[i, c] + m[i, c] * sigma[c] * eps[i, c], -65.0, +65.0)`

with independent standard normal noise `eps[i, c] ~ N(0, 1)`. Nominal healthy contacts satisfy `beta = 0`, `g[i, c] = 1`, `m[i, c] = 1`, and `p[i, c] = 0`. In addition to nominal Gaussian noise and spatially/temporally heteroscedastic variance, unmarked real-world mobile-EEG faults occur:

- **Coupled 3-DOF cap sway and abrupt mechanical slip-and-twist jumps**: Alongside smooth `< 1 Hz` walking sway (`d` within `±4.5 mm`, `theta` within `±0.085 rad`), `(d, theta)` may undergo rapid discrete coupled step shifts (`|Δd|` up to `~3.2 mm`, `|Δtheta|` up to `~0.055 rad` over `~10–30 ms`) and persist at the new offset.
- **Adjacent-electrode conductive sweat/gel bridging**: Unmarked multi-second intervals (`~4.5–8.2 s`) on up to `7–16` disjoint adjacent pairs (`||xyz[c1] - xyz[c2]|| < 30 mm`, up to ~54% of the cap during vigorous walking) with resistive mixing `beta[i, e] ∈ [0.22, 0.48]` (ramped smoothly on/off over `~0.12 s`), preserving pair sums while smearing local scalp gradients without variance inflation.
- **Biphasic electrode-skin polarization pops & multi-channel ribbon-tug bursts**: Both isolated single-channel events and spatially contiguous `3–5` channel ribbon-tug bursts injecting AC-coupled double-exponential transients `A * (exp(-(t - t_0)/tau_1) - rho * exp(-(t - t_0)/tau_2))` for `t >= t_0`, with `|A|` up to `~42 µV`, fast decay `tau_1 ∈ [0.05, 0.16] s`, slow opposite-sign rebound `tau_2 ∈ [0.45, 1.50] s`, and rebound ratio `rho ∈ [0.15, 0.45]`.
- **Multi-level & smoothly drifting high-impedance contact degradation**: Unmarked multi-second intervals (`~3.6–7.0 s`) affecting up to `18–26` electrodes concurrently (`6–9` channels per interval across overlapping zones) where contact gain `g[i, c]` either steps to deep or intermediate degraded levels (`g ∈ [0.12, 0.65]`) or drifts smoothly downward and recovers (`g_min ∈ [0.30, 0.62]`), while noise standard deviation rises to `m[i, c] ∈ [1.35, 3.35]`.
- **Front-end amplifier saturation**: Strong ocular blinks or polarization transients can drive linear potentials past `±65.0 µV`, hard-clipping observed values at `±65.0 µV` (not `NaN`).
- **Wireless packet and sector dropouts**: Both spatially clustered scalp-sector dropouts (`8–19` neighboring electrodes missing for `0.30–0.80 s`, inducing geometric collinearity between `d` and `theta`) and acquisition-bank dropouts (`48` of `59` electrodes missing simultaneously for `0.10–0.28 s`, making individual frames strictly underdetermined). Initial startup rows (`i < 25`) contain no bank dropouts or abrupt cap slips.

All 59 nominal channels and both translation coordinates `d = (d_x, d_y)` remain scored targets throughout every bout, including during dropouts, bridging, and saturation.

## Motor coordinates

The phantom has separate left and right stride phases in radians and positive dimensionless excursion factors. There is no fixed starting phase. Phase increases with time, one turn per stride. Left and right blocks of `z` have six columns each; within each block the true coefficients equal that side's excursion times

`[cos φ, sin φ, cos 2φ, sin 2φ, cos 3φ, sin 3φ]`

at that row and side. Angles differing by full turns are equivalent. Phase zero is the positive first cosine axis.

Stride rates lie within `0.5–1.7 cycles/s`, inter-leg phase difference stays within `0.5 rad` of opposition (`π`) modulo a turn, and excursion lies in `[0.5, 1.35]`. Cadence, relative phase, and excursion exhibit both smooth `< 1 Hz` modulations and rapid gait transitions (acceleration/braking ramps and unilateral stumbles over `~0.15–0.30 s`). No absolute position, excursion or velocity is prescribed at either boundary.

## Fixed causal non-minimum-phase signal path and kinematic output

The verifier passes the restored nominal field through `SensorGraph(xyz, lead).encode(z @ lead.T)` once per bout. The supplied `graph.py` defines the exact architecture and calibration:

- `firstLayer` is strictly causal with width 10 (`ZeroPad2d((9, 0, 0, 0))`: nine zero samples to the left, zero to the right, tap 9 aligned to current sample `t`) and 12 calibrated **peaked-latency non-minimum-phase** causal impulse responses (peaking at lags 1–2 with nonzero lag-0 tap, full passband gain across `0–6 Hz`, and polynomial zeros outside the unit circle) plus calibrated non-zero biases.
- Two hierarchical graph branches (`GE1` depth 1 with paracentral motor-strip emphasis; `GE2` depth 2 with longitudinal anisotropy and residual skip connection) operate on the 30 mm Euclidean adjacency prior with symmetric self-loop normalization, calibrated linear weights and biases, `LayerNorm` feature normalization, ReLU/ELU activations, and residual averaging before the grouped spatial readout `spatialLayer`.
- The graph runs on the full 59-channel nominal montage in evaluation mode, casts input to `float32`, preserves the time grid, and returns `float64` tokens of shape `N × 12`.

`Trajectory.decode(tokens, graph, lead, atlas)` returns `a` with shape `N × 6`. Tokens are the noiseless causal graph outputs. The supplied `graph` is an equivalent fixed instance with the same calibration, and `lead` is the nominal `59 × 12` matrix. No raw EEG, displacement, or stage-one arrays are supplied to `decode`.

Output columns are ordered left hip, left knee, left ankle, right hip, right knee, right ankle, in signed degrees relative to neutral (positive for flexion or ankle dorsiflexion, no wrapping). The session-specific `atlas` has shape `2 × 9 × 3` in degrees (side order left then right; joint order hip, knee, ankle). Row 0 gives the unscaled neutral-cycle mean; rows 1 through 8 give paired cosine then sine coefficients for harmonics 1 through 4 of that side's stride phase. Ground-truth angles equal the neutral mean plus that side's excursion times the sum of the eight harmonic terms, sharing the exact latent phase and excursion of the clean nominal EEG at that instant.

## Scoring and 3rd-order biomechanical safety bounds

The hidden suite has 12 regimes of four independent bouts each (`48` bouts total, `N = 1100`):

- **8 single-mechanism regimes**: nominal sway, coupled 3-DOF slips, adjacent sweat bridging, biphasic polarization pops & ribbon tugs, multi-level & drifting impedance degradation, rapid gait transitions, scalp-sector dropouts with twist, and acquisition-bank dropouts;
- **3 paired-compound regimes**: each combining two fault families concurrently (slips + sweat bridging, biphasic pops + heavy clipping nuisance, bank dropouts + stumble + multi-level impedance);
- **1 full compound-stress regime**: combining all fault families simultaneously.

Within each bout, let `D` be true cap translation, `X` clean nominal field, `Y` target joint angles, and `E = a - Y`. Every mean and RMS is over all entries of the indicated array, with `RMS(U) = sqrt(mean(U^2))`. All calculations use `float64` except the fixed graph and the waveform loss.

Velocity is `v[i] = 100 * (a[i + 1] - a[i])` (`N - 1` rows, no wrap or padding); acceleration is `acc[i] = 100 * (v[i + 1] - v[i])` (`N - 2` rows); angular jerk is `jerk[i] = 100 * (acc[i + 1] - acc[i])` (`N - 3` rows). Target velocity `V_Y` is computed identically from `Y`.

| Error axis (smaller is better) | Bout value | Pooled ceiling (12 regimes) | Single-mechanism ceiling (8 regimes) | Paired-compound ceiling (3 regimes) | Full compound-stress ceiling (1 regime) |
|---|---|---:|---:|---:|---:|
| Displacement (`mm`) | `RMS(d - D)` | `0.435` | `0.465` | `0.518` | `0.655` |
| Motor field (`µV`) | `RMS(z @ lead.T - X)` | `0.148` | `0.160` | `0.186` | `0.232` |
| Angle (`°`) | `mean(abs(E))` | `0.492` | `0.518` | `0.600` | `0.692` |
| Angular velocity (`°/s`) | `RMS(v - V_Y)` | `15.40` | `16.60` | `19.00` | `20.60` |
| Combined waveform error | `L(a, Y) - L(Y, Y)` | `6.12` | `6.42` | `7.25` | `8.30` |
| Worst 1.0 s window angle (`°`) | `max_{0 <= k <= N-100} RMS(E[k:k+100])` | `1.14` | `1.38` | `1.64` | `2.35` |

The combined waveform error uses `Trajectory()` with its fixed defaults (`alpha = 0.5`, `beta = 0.1`, `epsilon = 1e-5`). `L(P, Q)` is its scalar forward output on `float32` tensors `P.T` and `Q.T` in degrees: with `m = mean((P - Q)^2)`, `f = mean(abs(FFT(P) - FFT(Q)))` over all `N` unnormalized full DFT bins along time (including DC, no detrending, taper, padding or one-sided scaling), and `g(x) = x + 0.1 * log(1 - exp(-x) + 1e-5)`, `L = (g(m) + g(f)) / 2`, subtracting `L(Y, Y)` in `float32`.

Average the four bout values within each regime, then average the 12 regime values with equal weight. Every pooled ceiling and every regime's tier ceiling apply independently on all six axes.

In addition, every single sample of every bout must satisfy the following hard 3rd-order biomechanical and simulator safety bounds (all inclusive):

| Quantity | Allowed range / maximum |
|---|---|
| Motor coefficient `z` | `abs(z) <= 1.6` |
| Cap displacement `d` | `abs(d) <= 5.0 mm` |
| Left & right hip angle (cols 0, 3) | `[-22.0°, +48.0°]` |
| Left & right knee angle (cols 1, 4) | `[0.0°, +76.0°]` (strict non-hyperextension) |
| Left & right ankle angle (cols 2, 5) | `[-24.0°, +22.0°]` |
| Instantaneous angular velocity `v` | `abs(v) <= 620.0 °/s` |
| Instantaneous angular acceleration `acc` | `abs(acc) <= 9800.0 °/s²` |
| Instantaneous angular jerk `jerk` | `abs(jerk) <= 240000.0 °/s³` |

All limits are inclusive with no rounding, bonus for outperforming another axis, event selection, fitted alignment, or excluded interval. Reward is `1.0` only on successful execution with intact fixed code, valid outputs, strict causality verified for both stages, all hard safety bounds satisfied at every sample, and all pooled and per-regime ceilings met. Any violation gives `0.0`.
