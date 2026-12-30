# Pulse monitor calibration

## Integration

Implement these static methods in place under `/workspace/train_utils`.

| File | Call | Result |
| --- | --- | --- |
| `data_loader.py` | `FusionDataset.demix(record)` | Sensor information for the next stage. Choose the in-memory representation. |
| `model_handler.py` | `FusionGenerator.condition(measurements)` | A triple `(event, rgb, offsets)` in this order. |

The first result goes directly into the second call. Both stages must run in this pipeline. You may add helpers under `/workspace`. Replace both stub method bodies in their original classes. Leave the package initializer, existing dataset and network operations, `decode.py` and `weights.bin` intact. An independent copy of the supplied decoder processes your outputs. The solver never receives contact measurements or regime labels.

Return real finite vectors convertible with NumPy, without batch or channel dimensions. The grader reads them as float64. The first two have length N and represent clean synchronous measurements at 60 Hz. The event trace is in standardized pulse units per sample interval. The color trace is in standardized pulse units with its optical smoothing retained. The five offsets are in **60 Hz sample intervals**, each in [−5, 5]. Positive offset means a facial frame sees a later point on the wrist time line.

The entire record is available at once. Treat records independently and deterministically. A record is repeated in the same process and all three converted vectors must compare exactly equal. Run on CPU using the installed Python stack. The evaluation process can read the workspace and installed libraries. Keep source files readable, work in memory, keep stdout clear and use stderr for diagnostics. Do not access verifier assets, other processes or the network. The run has two CPU cores, a 3 GiB working memory budget and a 570 s execution limit within a 600 s verifier allocation.

## Measurements

Each graded record lasts 16 seconds, N = 960. The interface smoke input has N = 320 and checks shapes and execution only. Time starts at zero. Arrays use time first and zero-based indexing. For each prefix `e` (wrist) and `r` (face), the dictionary contains four arrays. M is N for the wrist and N/2 for the face.

| Key suffix | Shape and dtype | Meaning |
| --- | --- | --- |
| `_value` | (M, 12) float64 | Signed, calibrated observation in each channel |
| `_basis` | (12, 3) float64 | Response of each channel to pulse, common field and spatial field, in that order |
| `_sd` | (M, 12) float64 | Positive standard deviation of the ordinary sensor noise, in observation units |
| `_valid` | (M, 12) bool | True for a recorded measurement. False entries have zero filler. |

Thus `e_value` holds net event polarity counts from twelve wrist regions divided by 512. The signed sensitivity of each region includes its orientation. The face has four regions with three log-color variations each, ordered RGB within region. The face values are relative optical measurements, with pulse polarity encoded in the calibration.

The latent contact waveform y has population mean zero and population standard deviation one over the record. A positive peak denotes systole. Its shape and beat intervals can change within a record. The sensor model is defined on the wrist sample grid.

* The clean wrist measurement E is zero at index 0 and equals y[i] − y[i−1] thereafter.
* The synchronous optical measurement R is y convolved with a symmetric discrete Gaussian of standard deviation 2.6 samples, radius 10, unit sum and nearest-end extension. This models the combined optical and temporal response.
* Facial frame j at nominal index t = 2j samples R at t + d(t). The function d is linear between five equally spaced knots from 0 through N−2 inclusive. The knot values are the requested offsets. R at a fractional index uses linear interpolation with constant endpoint extension. The returned `rgb` represents R on the **unshifted** grid.
* In either camera, before corruption the row at time i is the basis matrix times a three-vector. Its first component is E[i] or the facial sample defined above. The other two components are unknown time-varying nuisance signals for that camera. They include motion and illumination and may overlap pulse frequencies. The basis is constant within a record.
* Ordinary noise is independent zero-mean Gaussian with the indicated standard deviations. Recorded samples may also contain additive, temporally correlated bursts affecting subsets of channels. A local disturbance can be shared by several channels with the same relative sensitivities as the pulse in those channels. Bursts can overlap and have no flag or prescribed amplitude bound. Wrist observations are rounded to the nearest multiple of 1/512 after noise and corruption. Missing entries can include entire time intervals and both cameras can have gaps at once and resume at different times. Repeated shared gaps may obscure most of a systolic upstroke or rebound. Beat morphology tends to recur within a record despite amplitude, width and interval changes. A valid entry can still be corrupted. Both cameras experience recurring local disturbances and shared interruptions throughout the suite. The suite includes slow and fast rhythms, respiratory variation and alternating beat amplitudes.

## Fixed waveform output

The scored pulse p is exactly `decode.decode(decode.load(), event, rgb)`. The supplied evaluation-mode network receives 320-sample windows at stride 160. Each trace in each window has its mean removed and is divided by its population standard deviation plus 1e−6. The network runs in float32. Overlap weights are 0.01 plus the symmetric 320-point Hann window, normalized at each sample by the sum of contributing weights. The resulting record is centered and divided by its population standard deviation. A nonfinite result fails. There is no lag adjustment, polarity selection, beat rejection or trimming of waveform errors.

## Score

There are twelve hidden acquisition regimes with five records each. Each row below is a separate error, lower is better. The pooled column bounds its arithmetic mean over all 60 records. The regime column bounds the arithmetic mean over **each** group of five. Both columns must hold for every row. Limits are inclusive and comparisons use unrounded values.

| Record error | Pooled | Each regime |
| --- | ---: | ---: |
| Waveform and optical error | 0.182 | 0.237 |
| Slope and event error | 0.0635 | 0.082 |
| Relative spectral error | 0.0425 | 0.0465 |
| Beat timing, ms | 1.075 | 2.00 |
| Registration, ms | 0.797 | 1.25 |
| Rebound contrast MAE | 0.0257 | 0.032 |

Let z = p − y. RMS means square root of the mean of all squared entries. In the two composite scores, a unit of sensor RMS carries six times the weight of a unit of decoder RMS to account for residual error in the frozen network.

1. **Waveform** uses √(RMS(z)² + 36 RMS(rgb − R)²). The sensor errors here and below use the submitted vectors before window normalization, compared with the synchronous clean measurements defined above.
2. **Slope** uses √(RMS(diff(z))² + 36 RMS(event − E)²). Here diff(z) contains the N−1 consecutive differences z[i+1] − z[i], without a sampling-rate multiplier. The event term uses all N entries.
3. **Spectrum** uses RMS(S(p) − S(y)) / RMS(S(y)). S consists of the magnitudes of the unnormalized real FFT of every complete 180-sample window starting at 0, 30, 60, …, multiplied before transformation by `numpy.hanning(180)`. Keep bins 2 through 27 inclusive. Use all retained magnitudes together.
4. **Timing** uses peak sets A for p and B for y. For either signal apply `scipy.signal.savgol_filter(signal, 11, 3)` with default edge mode, then `scipy.signal.find_peaks` with distance 24 and prominence 1.2. Retain indices 30 ≤ i < N−30 after detection. For every peak in A measure the absolute distance to the nearest peak in B, capped at 18 samples. Average these distances. Repeat with A and B exchanged. The error is the mean of these two averages multiplied by 1000/60. B is nonempty. An empty A costs 300 ms.
5. **Registration** uses the mean absolute error over the five offset estimates, multiplied by 1000/60.
6. **Rebound** uses the unsmoothed contrast C(x,k) = (x[k−3] + x[k+3])/2 − x[k]. For each b in B, k is the first maximizer of C(y,k) over integers b+5 through b+16 inclusive. The error is the mean of |C(z,k)| over those landmarks.

Every record must also satisfy all three integrity limits. The maximum absolute p is 3.10, the maximum absolute consecutive change of p is 0.71, and the absolute difference in peak counts between A and B is at most one. These are engineering checks for this simulated monitor. The binary reward is 1 only when the interface, replay, integrity and all error limits pass. Otherwise it is 0.
