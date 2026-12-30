# Regional pulse telemetry

## Deliverable

Complete the two existing Python modules. They run on CPU in distinct Python 3 workers in evaluation mode under `torch.no_grad()`. Keep the following PyTorch module classes and positional constructors.

| File | New instance per recording | One call per exposure | Return shape |
| --- | --- | --- | --- |
| spatial.py | SpatialAttentionHead(8).eval() | model(frame) | (8,8) |
| temporal.py | PulseTracker(4).eval() | model(features) | (2,) |

Implement the corresponding `forward` methods. You may change internals, add helpers in the same files and retain state in each instance. Neither constructor receives a recording identifier, length or target. Each file is loaded once. Workers receive fresh copies of single observations in increasing time order. The next observation is released only after the current answer. No rewind, later correction or communication between workers outside the readout is allowed.

Use self-contained deterministic code with installed CPU libraries (including NumPy, SciPy and PyTorch). Return a real numeric array, tensor or sequence convertible with `np.asarray` to the exact shape, finite after float64 conversion. Do not use files, subprocesses, network access, side channels, per-recording lookup tables or verifier internals. Workers have read access to installed libraries and no writable data directory. Keep `core.py` unchanged. Only the two specified source files are submitted. Run within the full verification budget of 600 seconds (580 seconds for the Python verifier including worker startup), two CPU cores and 3 GiB combined working memory including the harness. Single-threaded numerical libraries are configured. Time and memory do not yield bonus points.

## Camera coordinates and units

Each stream is 840 consecutive exposures at 30 Hz. Index 0 is the first exposure. Each float64 `frame[row,column,channel]` has shape (8,8,8). Rows increase downwards and columns to the right in the registered facial crop. The 64 cells represent areas of skin, with fixed correspondence over time. There is no batch dimension.

| Channels | Meaning |
| --- | --- |
| 0 through 2 | Linear red, green, blue regional intensities in relative camera units. Three zeros mark missing data. Valid values are strictly positive, with no clipping at 1. |
| 3 through 5 | Positive contemporaneous red, green, blue reference intensities at the same site under nominal perfusion, with measured exposure and white balance applied. Available even when missing. |
| 6 | Positive green excess optical depth per unit pulsatile blood volume, between 0.002 and 0.008. |
| 7 | Nominal local standard deviation of the independent sensor error in pulse units, between 0.1 and 1.6. |

Up to 30 consecutive frames can have all cells missing. Otherwise at least 32 sites are valid. Each stream starts with at least 90 frames of partial or full visibility. Sites with missing data carry no pulse observation.

At a valid cell define the three optical depths as negative natural logs of measured intensity divided by matching reference. The camera's calibrated pulse reading is green depth minus the mean of red and blue depths, divided by channel 6. Its unit is dimensionless and positive for increased absorption. It consists of the common clean pulse, a site- and time-dependent interference term and independent zero-mean sensor error with the supplied standard deviation. The interference term includes every structured optical artifact, including coherent illumination errors. It excludes the independent sensor error.

## Regional interface and fixed electronics

Return one logit in [−40,40] for every cell, even if unavailable. On each visible frame, the electronics assign zero to missing cells and apply a single spatial softmax over all valid logits. The largest resulting weight must be at most 0.16 (absolute numerical tolerance 1e−10). This limits the influence of a single local optical fault. On complete loss all weights are zero.

The immutable `core.Readout().double()` defines the electronics exactly. Its batched call takes float64 tensors of frames (T,8,8,8) and logits (T,8,8) and returns features (T,4) and weights (T,8,8). Batching has no effect on temporal support. The first two outputs use only the present and earlier observations. The tracker receives a float64 vector of length four per exposure.

| Index | Signal |
| --- | --- |
| 0 | Gated readout of the weighted pulse reading in pulse units |
| 1 | Gated readout of its backward difference in pulse units per frame |
| 2 | Weighted population standard deviation of the regional pulse readings before temporal processing |
| 3 | Visibility, 1 if any site is valid and 0 otherwise |

The ungated reading and spread are zero in a blackout. The first ungated difference is zero. The first two features can retain filter transients when visibility changes. No separate spatial data reaches the tracker.

## Targets and clock

Return `(pulse, bpm)` at each exposure n for target index i = n − 6, a fixed delay of 200 ms. Every output, including startup and blackouts, must lie in [−3,3] pulse units and [45,150] beats per minute. During startup any in-range estimates are acceptable before the scored portion, subject to the slope boundary below.

The clean target z[i] is the common signed pulsatile component before optical contamination, with zero resting level and typical fundamental peak amplitude about one. It includes changing amplitude, phase and higher harmonics. Respiratory modulation and tissue compliance can change the relative amplitudes and timing of reflected components. No individualized rescaling, phase shift, polarity flip, detrending or normalization is applied to the score. The driving cardiac clock has time-varying frequency between 0.75 and 2.5 Hz. The rate target b[i] is 60 times the arithmetic mean of the driving frequencies in Hz at indices i−29 through i inclusive. It can change within a few beats. The driving clock continues through missing observations.

## Scored signal and optical calibration

The 12 rows use one fixed set of synthetic recordings. The following laws apply to every row. Realized parameters, random seeds, field trajectories and loss schedules are private. The ceilings apply to the fixed suite. Arbitrary disturbances satisfying only the camera ranges do not define substitute recordings.

Write t = i/30 seconds, x = column/7 and y = row/7. At a visible site with depths R,G,B define the two measured light fields L = (R+B)/0.064 and C = (R−B)/0.038. They include motion, tint, shadows and reflections, even when these track the heart rate. In pulse units the entire structured contamination is

    a[i,j] = p[j] L[i,j] + q[j] C[i,j] + 0.056 sin(2π(1.18 t + x − y) + ψ).

Each site has fixed (p,q) = s(u,v) with independent uniform draws s in [0.35,1.38], u in [0.38,0.72], v in [−0.78,0.78]. The single phase ψ is uniform over one turn per recording. Green depth is 0.032 L plus channel 6 times (z + a + ε). Conditional on camera calibration the ε are independent Gaussian samples with standard deviations given by channel 7. There is no additional common illumination term or free pulse gain.

The visible field variation separates these coefficients from a common signal. Specifically, allow one arbitrary common value per visible frame, two constant coefficients per site for L and C, and two global coefficients for sine and cosine of 2π(1.18 t + x − y). The resulting linear map to all valid samples of each recording has full column rank. This is a noiseless calibration property over the recording. Instantaneous separation and noise-free estimates are not assumed.

### Pulse scale and clock

Below S(r) denotes sin(2π r t + φ) with a fresh independent uniform phase per occurrence, also fresh per harmonic. U(a,b) denotes an independent uniform draw once per recording or harmonic as applicable. The private row parameters f and d are the nominal frequency and excursion scale in Hz, respectively, with 0.9 ≤ f ≤ 2.3 and 0.03 ≤ d ≤ 0.10. The driving phase θ advances by 2π F[i]/30 radians at each sample including the first, starting from an independent uniform phase. Each row contains two recordings of each type.

* In the first type F = f + U(−0.04,0.04) + d (0.78 S(U(0.043,0.079)) + 0.31 S(0.123)). The clean target is (1 + 0.089 S(0.096)) sin θ + U(0.115,0.185) sin(2θ + U(−1,1)) + 0.043 sin(3θ + 0.35).
* In the second type F = f + U(−2,2)/60 + 1.5 d (0.77 S(U(0.10,0.18)) + 0.23 S(0.27)) + S(0.041)/30. The clean target is the sum of three tissue displacements. Their nominal amplitudes A are (1, U(0.17,0.31), 0.075) and phase offsets δ are (0, −0.75, −1.4) radians.

For the second type the following relations define the target calibration only. For harmonic h = 1,2,3 let ω = 2π h F, α = 1.3 ω, k = (1.18 ω)², Q = exp(−𝑖 ω/30) with imaginary unit 𝑖. The complex excitation has amplitude envelope E = A[h] (1 + 0.13 S(0.232) + 0.075 S(0.065)) and angle β = h θ + δ[h] + (h−1)(0.35 S(0.077) + U(−0.6,0.6)). With backward difference D X[i] = 30 (X[i] − X[i−1]), the displacement X satisfies

    D² X[i] + α[i] D X[i] + k[i] X[i−1]
      = Re{ E exp(𝑖 β) [900(1−Q)² + 30 α (1−Q) + k Q] } at i.

Displacement and velocity are zero just before index −150. The clock and tissue response run from −150 through 839, with camera data starting at 0. Both types have fixed absolute scale, including during outages.

### Visibility and regional feasibility

Each recording has four disjoint complete outages wholly within scored targets 120 through 833. Outside these intervals a fixed number of sites per row is missing at each exposure, with membership varying over time. For every recording in row r let H be the RMS of the seven smallest absolute interference values among **visible** sites per scored visible frame, pooling all seven values from every such frame. With I[r] the row's regional ceiling, the suite guarantees

    H ≤ 0.60 min(I[r], 0.0466).

This bounds the physical interference floor under the 0.16 cap since seven equal shares are each below the cap, with room for strictly positive weights elsewhere. This property uses latent interference only to characterize the recordings. The scored regional error always uses the actual submitted mixture.

## Scoring

There are 12 hidden acquisition regimes, each with four independent recordings. For each recording use target indices 120 through 833 inclusive. Let e[i] be the pulse reported at exposure i+6 minus z[i]. Use the actual error at index 119 for the first difference. Let w[i,j] be the regional weight at exposure i and a[i,j] the latent interference at site j in calibrated pulse units.

| Error | Definition | Pooled ceiling |
| --- | --- | ---: |
| Regional interference | Square root of mean over visible frames of sum over sites j of w[i,j] × a[i,j]² | 0.0466 |
| Pulse | Square root of mean e[i]² | 0.0187 |
| Slope | Square root of mean (e[i] − e[i−1])² | 0.0113 |
| Rate | Mean absolute difference between bpm reported at exposure i+6 and b[i] | 0.1458 |
| Blackout pulse | Square root of mean e[i]² on targets with no visible sites at i | 0.0474 |

Each hidden regime has a fixed set of ceilings. Apply each row to its four recordings together. Regime labels are for scoring only and are unavailable to either module.

| Regime | Regional interference | Pulse | Slope | Rate | Blackout pulse |
| --- | ---: | ---: | ---: | ---: | ---: |
| R01 | 0.0467 | 0.0127 | 0.0068 | 0.1411 | 0.0312 |
| R02 | 0.0467 | 0.0205 | 0.0114 | 0.1587 | 0.0474 |
| R03 | 0.0455 | 0.0149 | 0.0098 | 0.1184 | 0.0354 |
| R04 | 0.0470 | 0.0278 | 0.0126 | 0.2306 | 0.0734 |
| R05 | 0.0460 | 0.0145 | 0.0108 | 0.1113 | 0.0312 |
| R06 | 0.0455 | 0.0194 | 0.0099 | 0.1461 | 0.0525 |
| R07 | 0.0459 | 0.0131 | 0.0067 | 0.1347 | 0.0308 |
| R08 | 0.0456 | 0.0141 | 0.0118 | 0.1035 | 0.0274 |
| R09 | 0.0478 | 0.0218 | 0.0087 | 0.2168 | 0.0565 |
| R10 | 0.0472 | 0.0183 | 0.0111 | 0.1285 | 0.0461 |
| R11 | 0.0466 | 0.0189 | 0.0135 | 0.1239 | 0.0453 |
| R12 | 0.0484 | 0.0221 | 0.0182 | 0.1363 | 0.0492 |

For every mean concatenate eligible target samples across the relevant recordings before averaging. Visibility refers to the target frame. Pulse, slope and rate use all targets including blackouts. Never difference across a recording boundary. All ceilings are inclusive with unrounded scores. Reward is 1 only when all 65 metric comparisons, every interface requirement and all frame limits hold. Otherwise reward is 0.

The short constant input in `smoke.py` checks only interface compatibility.
