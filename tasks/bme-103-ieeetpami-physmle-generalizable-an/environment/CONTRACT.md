# Measurement contract

## Acquisition

One call covers one synchronized record. Evaluation records are 60 seconds at exactly 30 frames/s, with no missing timestamps. The first frame has index zero and time zero. A frame index can be fractional when describing a crest. The whole record is available offline. Do not transfer information between calls.

The fixed `camera.run(raw, query, sensitivity, position, anchors, centers)` in `camera.py` supplies the two stages below. Its raw and query arrays have shape (25, N, 6) with N frames. Raw channels are three optical readings and three reference signals. Query channels contain low-level camera state. The factory calibration runs before your reconstruction. The signals used for both stages are dimensionless changes in optical density in the small-signal regime, positive for increased absorption. Every floating input is a finite NumPy float64 array.

### Spatial reconstruction

Implement `MLoraLinear.recover(self, observation, sensitivity, position)` in `MoE/Lora.py`.

* `observation` has shape (25, N, 3), ordered by facial region, time, then red, green, blue. All three colors are simultaneous. Each row stays on the same nominal region. Row order carries no spatial meaning.
* `position` has shape (25, 2) with horizontal and vertical coordinates in a normalized square from −1 to 1, positive right and down. The five-by-five grid is permuted as a unit with the other region data.
* `sensitivity` has shape (25, 3). These positive relative optical path gains apply only to the pulsatile component of the corresponding region and color.
* Return a single float64 NumPy array of shape (3, N) with the recovered **reference-site pulsatile absorption** in RGB order. Preserve its calibration, polarity and time origin. No output normalization, delay compensation or sign search is applied by the scorer.

The ideal reference-site blue trace is the volume pulse in optical units. Green has twice its amplitude. Red has the same waveform with a slowly varying, positive red-to-blue amplitude ratio. The gain at a region multiplies the corresponding ideal color. A small slow local gain fluctuation common to all colors can remain after calibration. Transit time between regions is negligible.

The observation additionally contains an additive illumination field, affine in the two supplied coordinates independently in each color at each frame. Local shading contributes a separate signal per region with approximately equal coupling to all three colors (up to 4% deviation per color from unity). These terms can exceed the pulse and can occupy its frequency band. There is also independent read noise with region- and color-dependent variance. During tracking failures, individual regions can have large colored disturbances. Reliability changes within a record, sometimes across many regions at once. There is no validity mask. Gains, positions and time stamps remain available throughout.

### Evaluation sampling guarantees

The suite uses a fixed sample of independent noise and motion draws, with the following acceptance bounds per record. These are properties of the acquisition. There is no required estimator and no supplied tracking mask.

* Each region's nominal gains are a uniform factor in [0.48, 1.52] times independent uniform color factors in [0.81, 1.19]. The blue reference RMS P is in [0.0013, 0.0032]. The red-to-blue anchors at 80% and 100% lie in [1.23, 1.50] and [0.45, 0.69] respectively.
* A region is usable at a frame if no tracking disturbance covers it. At most 28% of region-frame pairs are affected. A regular frame has at least 13 usable regions. At most 130 frames are nonregular, with runs of at most 45 consecutive nonregular frames and at least 3 usable regions even then.
* For m regions, consider any reference change v = (r, 2b, b), with arbitrary real r and b. Its nominal response has rows given by the componentwise product of the region gains and v. The minimum Frobenius distance of this response from **any sum** of a per-color affine spatial field and a per-region gray offset is at least `k sqrt(m) ||v||₂`. This holds with k = 0.08 on the full grid and k = 0.05 on the usable set of **each regular frame**. It covers changes of amplitude and color ratio together.
* Relative gain drift is bounded by 0.19 in absolute value. Shading color factors are fixed per region and color within a record. The RMS of shading times the departure of these factors from unity is at most 0.07 P. Independent zero-mean Gaussian read noise has fixed standard deviation per region and color, at most 0.001 optical units. Its realized RMS is at most 0.55 P. Both RMS bounds use all regions, colors and frames before tracking masking.
* On regular frames restrict to usable rows and let S be the nominal pulse response remaining after orthogonal removal of the affine and gray fields defined above, separately per frame. Let E be observation minus nominal response on those rows. Over the entire record, `|sum(S * E)| <= 0.03 sum(S * S)` with elementwise products summed over those rows, colors and regular frames. This limits coherent calibration error even when instantaneous noise is large.

Tracking bursts have random region and start, duration 30–114 frames before end clipping, and a fixed random RGB direction times temporally correlated noise. Brief simultaneous failures may additionally affect 13 random regions for 25 frames at a time. Burst amplitudes are at most 0.026 per color per unit population standard deviation of the driving process. Simultaneous failures add independent Gaussian disturbances of standard deviation 0.014. Bursts can overlap. Gain drift, shading and burst drivers use independent Gaussian sequences smoothed in time with Gaussian standard deviations of 85, 4 and 1–5 frames respectively and scaled to unit population standard deviation without centering. Drift then has scale 0.036. These disturbances are drawn independently of the physiological clocks and pulse phases given the acquisition settings. The accuracy limits grade the fixed suite, not worst-case realizations of Gaussian noise.

### Physiological outputs

Implement `measure(rgb, anchors, centers, fps)` in `utils.py`. Its inputs are a copy of the (3, N) reconstruction, a length-two float64 vector, an int64 vector of frame indices, and the scalar 30.0. The two entries of `anchors` give the device's reference red-to-blue amplitude ratios at 80% and 100% saturation respectively, in decreasing order. The calibration is linear between these endpoints. This refers to the underlying instantaneous pulsatile amplitudes. The optical input is already expressed relative to the steady light level.

Return a tuple `(beats, hr, rr, sat)` of four finite one-dimensional NumPy float64 arrays. Each rate or level track has one value for each center, in input order. Evaluation centers are 300, 360, ..., 1500. Intervals below include the left endpoint and exclude the right. All target means are arithmetic means of the underlying per-frame values.

Both clocks assign each rate to the **ending frame** of a one-frame interval. Let H[n] be the heart rate in beats/min and R[n] the breathing rate in breaths/min. Let φ and ψ be unwrapped cardiac and respiratory phases in cycles, with independent unknown initial offsets φ[−1] and ψ[−1] one frame before time zero. For every frame n from 0 through N−1, the clocks satisfy

* ψ[n] = ψ[n−1] + R[n] / 1800
* φ[n] = φ[n−1] + H[n] / 1800

There are 1800 frames per minute. The breathing modulation of H[n] and of the pulse envelope at frame n uses ψ[n], allowing the envelope phase offset described below. The optical pulse at that frame uses φ[n], so frame zero already includes both first increments.

For each center c, the scorer averages H[c−90] through H[c+89] (180 values) and R[c−210] through R[c+209] (420 values), inclusive. These are the same rates that advance the clocks into those frames.

| Array | Required quantity |
|---|---|
| beats | All systolic crests in the record, sorted, in fractional frame indices |
| hr | Mean cardiac clock rate in beats/min over [c−90, c+90) |
| rr | Mean breathing clock rate in breaths/min over [c−210, c+210) |
| sat | Mean oxygen saturation in percent over [c−60, c+60) |

The pulse has a dominant fundamental and weaker second and third harmonics. Shape is stable within a recording. Its clock and envelope vary with breathing and with slower cardiovascular changes. The breathing component of clock modulation and the breathing component of amplitude modulation can have a phase offset. Respiratory frequency lies in 0.15–0.40 Hz. Heart rate can change substantially within one minute. The rate targets refer to the generating clocks, independent of crest detection and sample quantization. The saturation trajectory is smooth and may include a decline and recovery.

For reproducible event labels, the bench defines a reference crest by a local maximum of the clean blue samples, with at least nine frames between maxima and prominence at least 0.25 times the full trace population standard deviation (SciPy find_peaks conventions). Its time is the vertex of the quadratic through that sample and its immediate neighbors. There is no corresponding required procedure for the estimate.

## Scoring

Scores are lower-is-better. For waveform and optical error only, discard the first and last 60 frames. No alignment or fitting to the target is performed. The per-record errors are as follows.

1. **Waveform loss** uses the green channel. For each of estimate and reference, subtract its trimmed mean and divide by its own trimmed population standard deviation. With resulting vectors u and v, loss is `1 − dot(u,v) / (norm(u) * norm(v) + 0.001)` using Euclidean norms. This is the supplied `MyLoss.P_loss3` on standardized traces.
2. **Optical error** is the Frobenius norm of the trimmed RGB reconstruction error divided by the Frobenius norm of the trimmed reference RGB array.
3. **Crest error** is symmetric in estimate and reference. In each direction, for each source event in [60, N−60), take the absolute distance to the nearest event anywhere in the other list, multiply by 1000/30 to give milliseconds, and cap at 400 ms. Average over source events. Take the arithmetic mean of the two directional averages.
4. **Heart-rate error**, **breathing-rate error** and **saturation error** are the respective means over centers of the absolute difference from the target. Saturation error is in percentage points.

There are 12 hidden regimes of five records each. Each regime score is the arithmetic mean of its five errors on that axis. Each pooled score is the arithmetic mean across the 12 regime scores. All limits are inclusive, with no rounding. The last column also applies to each individual center of every recording.

| Error | Pooled maximum | Maximum in each regime | Maximum absolute error at any center |
|---|---:|---:|---:|
| Waveform loss | 0.00076 | 0.00128 | — |
| Optical error | 0.047 | 0.058 | — |
| Crest error (ms) | 1.48 | 2.60 | — |
| Heart rate (beats/min) | 0.042 | 0.057 | 0.26 |
| Breathing rate (breaths/min) | 0.085 | 0.095 | 0.58 |
| Saturation (percentage points) | 0.47 | 0.70 | 2.16 |

### Hard validity limits

* The entire reconstruction must be finite with absolute values at most 0.08. Green must have population standard deviation above 0.000001 on the full record and nonzero variance in the scoring interval.
* Beat count must be between 2 and N/8 inclusive. Indices lie in [0, N), adjacent spacings are at least 8 frames and at least one event lies in [60, N−60).
* Every reported heart rate lies in [38, 180], every breathing rate in [9, 24] and every saturation in [80, 100]. These are phantom operating bounds.
* All shapes, dtypes, ranges, pooled, regime and individual limits must pass. The reward is 1.0 on success and 0.0 otherwise.

## Integration and resources

Use Python 3 and installed CPU libraries. Keep `camera.py`, `MyLoss.py` and all bytes in `MoE/Lora.py` before the indented `def recover(` line unchanged. The frozen projection, gates and their original forward path must remain active. You may replace the body of that method, append helpers, edit `utils.py` and add local modules under `/workspace`. The existing utility functions are legacy code, with no accuracy guarantee. The harness calls the two stages through the frozen driver. Use only the stated stage inputs. Do not override the driver, intercept imports, read test files, communicate through external state or use the verifier as an input. Keep stdout clear for the harness. No network, GPU, external data or training is needed.

The verifier uses one Python worker for the suite with a repeated packet for an exact repeatability check. Repeated results must be numerically identical element by element. Total verification has a 570-second inner limit and a 600-second outer timeout on two CPU cores. Keep total peak memory below 3 GiB including the verifier. The public 30-second smoke input is for shapes and types only. Run `python3 smoke.py` from `/workspace` after implementing both stages.
