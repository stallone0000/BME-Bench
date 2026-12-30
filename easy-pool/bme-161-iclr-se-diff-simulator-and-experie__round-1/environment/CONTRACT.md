# Causal twelve-lead calibration and training contract

## Execution and commit boundary

Only edit `utils/calibration.py` and `utils/simulator_trainer.py`. Include helpers there. The harness checks digests of the engine, plant, frontal kernel, decoder and both package initializers. Work on CPU with one numerical thread per worker. Two workers process independent subjects. The full verifier has 600 s on two CPUs. The sum of peak RSS for the parent and both workers must be ≤ 3072 MiB. No external files, test access, network, process control, runtime patching or side effects. Inputs including the decoder, its weights and the schedule are read-only. Use deterministic computations. No state may persist between calls except the explicit handoff below. Repeating a subject after another must reproduce all submitted arrays including memory to absolute tolerance 1e−12.

A subject has five successive visits numbered 0 through 4. The harness calls `utils.calibration.fit(data)` at each visit with all ten current calibration beats together. Return a tuple `(c,d,w,A,B)` or `(c,d,w,A,B,memory)`. The first five arrays form eta. Memory is a one-dimensional array of at most 9500 values, empty if omitted. Every returned array must be a plain, finite NumPy float64 ndarray. The harness copies these values, scores eta immediately on four withheld beats and runs the training probe before releasing the next visit. The next call receives only copies of the last committed eta and memory beside the current capture. No access to future captures, training probes, query clocks, scores or ground truth in fit. No revisions. Time order inside the ten-beat challenge panel has no meaning.

## Input dictionary

All input arrays are NumPy float64. Scalars are Python floats except epoch (int).

| Key | Shape | Meaning |
|---|---|---|
| epoch | scalar | visit number |
| previous | tuple or None | last committed eta, None at enrollment |
| memory | vector | last committed memory, empty at enrollment |
| y | 10 × 12 × 300 | recorded mV, whole unavailable traces are NaN, other traces finite |
| phase | 10 × 300 | unwrapped instrument phase in radians, increasing, zero at sample 100 |
| u | 10 | distinct settings in [−1,1], sum zero, five negative and five positive |
| center, width | 5 each | fixed nominal centers and positive widths, radians |
| load, sd | 95 × 4, 95 | subject's spatial and independent process scales |
| bias | 6 × 2 | chest reference coefficients for this visit |
| hp, dial | scalars | known high-pass pole and nominal low-pass pole |
| sigma | 10 × 12 | positive stationary noise standard deviations, mV |
| rho | scalar | shared lag-one noise correlation in (0,1) |

Lead order is I, II, III, aVR, aVL, aVF, V1 through V6. Independent source order is I, II, V1 through V6. Landmark order is P, Q, R, S, T. All indices are zero-based. Each window spans samples 0 through 299 at 500 Hz, time (index − 100)/500 s. Phase is a trigger reference. Instantaneous rates from successive phase increments lie in [45,105] bpm. At enrollment every lead has at least four traces of each sign. Later each limb channel retains at least three per sign. Two or three entire chest channels are unavailable per follow-up and additional chest channels can lose a whole challenge sign.

## Clean source and evolution

Eta has shapes (5,), (5,), (5,), (8,5), (8,5). `utils.plant.render(eta,u,phase)` defines the clean response in anatomical coordinates. Timing and widths are shared across leads. For each beat and landmark let δ be phase − c − u d wrapped to [−π,π). Source drive is the landmark sum of −δ exp(−0.5 (δ/w)²) times A + u B in mV/s. Projection M gives III = II − I, aVR = −(I+II)/2, aVL = I − II/2, aVF = II − I/2 and leaves chest leads unchanged. Voltage starts at zero in every crop. For n = 0 through 298, voltage at n+1 is voltage at n plus (projected drive at n − voltage at n)/500. There is no circular join.

Define the physical state x by concatenating the following blocks in order, flattening each in row-major order. Width factors broadcast over source rows.

1. A w² / 7.5 (40 entries) and B w² / 7.5 (40 entries), normalized peak scales at 7.5 rad/s.
2. (c − center) / width, d / width, w / width (five entries each).

At enrollment the last three blocks lie in [−0.22,0.22], [−0.28,0.28] and [0.89,1.11] respectively. For each subsequent visit the true x is the preceding true x plus load @ z + sd * e. Here z and e are fresh independent vectors of 4 and 95 independent standard normal entries. The four modes model correlated electrical axis, respiratory, recovery and activation changes. The nominal arrays, load and sd are fixed per subject. Enrollment ranges do not constrain later states. The phantom and submitted eta must always satisfy all these inclusive limits.

* 0.035 ≤ w ≤ 0.50, |c| + |d| ≤ 2.95, |A| + |B| ≤ 6000 componentwise.
* Adjacent centers have gap ≥ 0.04 rad for every u in [−1,1].
* Absolute clean voltage at every withheld query sample is ≤ 5 mV.

## Acquisition chain

1. The clean capture uses phase − jitter[:,None]. The unobserved per-beat jitter is shared by all landmarks and leads, has magnitude ≤ 0.08 radians and has zero sum and zero dot product with u (up to 1e−12). There is no resampling.
2. In the clean response write the limb terminal potentials relative to the right arm as (0,I,II). A single unknown permutation of those three signals gives (r,l,f) at the recorder for the entire visit. At visit 0 the permutation is the identity. At each later visit any permutation is possible. Form recorded I′ = l − r, II′ = f − r and the other four frontal leads by the same M relations using I′ and II′. Recorded chest channel j before filtering is anatomical V(j+1) − bias[j,0] I′ − bias[j,1] II′ for j = 0,…,5. The bias terms represent deviations from an equal-weight terminal reference. No chest reordering.
3. On each resulting trace s, initialize filter states L[−1] = H[−1] = 0. In order from sample 0, L[n] = p L[n−1] + (1−p) s[n] and H[n] = hp H[n−1] + L[n] − L[n−1]. The unknown common low-pass pole p is in [0.22,0.72] with |p − dial| ≤ 0.115. Both poles may change at each visit. The high-pass pole hp is in (0,1).
4. Each observed y trace equals H plus its own offset and linear drift, stationary zero-mean Gaussian noise with covariance sigma² rho^|i−j| at samples i,j and possibly one abrupt additive offset change persisting to the end. The change has magnitude 0.16–0.64 mV and can begin with 4–13 samples of extra independent zero-mean white Gaussian noise of standard deviation 0.06–0.19 mV. Measurement noise is independent across traces. Missingness applies to recorder channels.

Queries are clean, with instantaneous rates in the same range, challenges in [−1,1], no jitter, canonical M, no reference error, filtering, baseline, motion or noise. There is no independently submitted voltage array.

## Training interface

Keep the supplied `get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase)` entry point in `utils.simulator_trainer` and its clean-latent decoding path. The provided decoder must run on the actual input. Repair `beat_losses` in that module. The engine in `engine.py` fixes the schedule, deterministic initial decoder weights and probe distribution. These are numerical training probes, with no claim of trained signal quality. Inputs xt and noise_estim are double CPU tensors (4,4,128), t is a length-four vector of zero-based schedule indices. The decoder gives four beats, transposed by the entry point to h of shape (4,12,300). The remaining inputs are the fitted tuple and NumPy float64 query arrays u (4,) and phase (4,300), in matching order.

Return one CPU torch.float64 tensor of shape (3,) containing the following mean losses, in order. The mean is over all entries indicated, including batch. Preserve the graph to noise_estim for each loss. No gradient is requested for the fitted parameters.

1. **Dynamical residual**. D is 500 times the forward sample difference of h, without padding. F is `plant.drive(eta,u,phase)` minus the voltage at the left sample of each transition (unit decay rate). Score the mean squared difference of D and F over all twelve leads and 299 transitions.
2. **Frontal residual**. Compare D on the first six leads to the six parent combinations of F given by `utils/frontal.py`. In order they are II−III, I+III, II−I, −(I+II)/2, (I−III)/2, (II+III)/2, using the corresponding rows of F. Take the mean squared difference over those six leads and all transitions. The parent voltages are the decoded states even when the decoded leads violate the projection.
3. **Spectral residual**. S of a trace is the natural log of 0.05 plus the magnitude of its unnormalized 300-point real FFT after subtracting that trace's mean, i.e. log(0.05 + |FFT|). Use bins 1 through 24 inclusive, up to 40 Hz. No taper, padding or one-sided doubling. Average squared differences of S over all 16 pairs of decoded beat and clean fitted query beat, matching lead and bin, then over all leads and bins.

Each scalar and every component of its gradient with respect to noise_estim must be finite and within `2e-8 + 2e-7 * abs(reference)` of the independent calculation using the submitted calibration. No rounding or clipping.

The decoded input must be (xt − sqrt(1−α) noise_estim) / sqrt(α), α = diffused_model.alphas_cumprod[t] broadcast over channels and positions. A forward hook checks the decoder input at each visit with absolute and relative tolerance 1e−12. The training function receives eta without memory.

## Binary score

Four hidden acquisition regimes each have 48 distinct subjects with five visits apiece. At each visit let H and T be the clean fitted and true voltages on the same four withheld queries. E = H − T. RMS is the square root of the unweighted mean of squares over all indicated entries, including all four queries and all twelve leads unless restricted below. No realignment, scaling or baseline correction.

| Axis | Visit error |
|---|---|
| Voltage in µV | 1000 RMS(E) |
| Slew in mV/s | 500 RMS(forward time difference of E), all 299 transitions |
| Atrial in µV | 1000 RMS(E on samples 0 through 64) |
| Late in µV | 1000 RMS(E on samples 150 through 299) |
| Outage in µV | 1000 RMS(E on chest channels absent from all ten capture rows), follow-up visits only |
| Guidance in % | 100 ‖Gfit − Gtrue‖ / (‖Gzero − Gtrue‖ + 1e−12) |

G is the gradient with respect to noise_estim of the first loss plus the second plus ten times the third, equivalently the same weighted sum of the three gradients. Gfit uses the submitted training path. Gtrue uses true eta. Gzero uses zero A and B with the same decoded-state decay. All three use the same probe and identical decoder weights. Norms are Euclidean over all entries.

Average each axis over eligible visits within each subject, then over the subjects of each regime, then over the four regimes, using arithmetic means at every level. The pooled mean and each regime mean must independently meet every corresponding ceiling below. All comparisons are inclusive and use unrounded float64 values. Reward is 1.0 only when execution succeeds and every integrity, resource, physical, training and error check passes. Otherwise it is 0.0.

| Scope | Voltage | Slew | Atrial | Late | Outage | Guidance |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 5.68 | 0.282 | 4.38 | 5.51 | 7.6 | 2.42 |
| Cable reseat | 5.4 | 0.282 | 4.25 | 5.06 | 7.16 | 2.45 |
| Slow front end | 5.98 | 0.278 | 4.58 | 5.98 | 7.95 | 2.4 |
| Motion dropout | 5.84 | 0.29 | 4.47 | 5.63 | 7.75 | 2.43 |
| Axis excursion | 5.88 | 0.293 | 4.56 | 5.71 | 8.12 | 2.53 |
