# Binocular pulse monitor

## Submission boundary

Edit both `model.py` and `post_process.py` in `/workspace`. Each must be a changed regular file. Leave `sensor.py` byte-for-byte intact. The evaluation imports only these three files from your workspace. You may add helpers inside either submitted file and import between them. There is no executable or file-based submission interface.

The two stages run in separate, unprivileged Python 3 processes. The caller owns acquisition, waveform integration and scoring. Each process can serve multiple records. Functions must depend only on their current arguments, work offline, be deterministic and leave stdout unused. No cross-record state, side channels, test inspection or modification of the runtime or grader. Use the installed CPU libraries. Stay within 3 GiB total for the pipeline on two CPU cores. A 540 s guard covers the whole suite within a 600 s verifier budget. Timeout or process failure fails the task. There is no speed score.

## Instrument

Every capture lasts 60 s. The integer sampling frequency `fs` is 10 or 30 Hz. With `N = 60*fs`, sample i represents time i/fs in seconds, starting at zero. There are no missing samples. The inputs are synchronized at exposure time, including the accelerometer. Optical responses to movement may lag the inertial readings.

The sensor starts with 12-bit monochrome exposures. Each binned image has 16 rows and 40 columns. All indices are zero-based. Pixel (0,0) is the top left. Rows increase downwards and columns to the right. Columns 0–19 and 20–39 cover the two eyes in camera order. The first and last column of **each** view image a stationary nonpulsatile trim surface under the same illumination. There is no fixed anatomical mask. Fit and tilt change the visible skin, eyes and lids. Blinks, gaze shifts and localized glare can swamp tissue reflectance. Increasing blood volume decreases diffuse skin intensity. The two eyes share cardiac timing, with small optical timing offsets and differing pulse amplitudes.

The simulated rig includes a varying common exposure, quantization, intensity-dependent sensor noise, spatial shading and mount movement. Motion can have directional, delayed and nonlinear effects, with changing coupling within one record. Cardiac and motion frequencies may cross. The pulse has changing amplitude, a fundamental and higher harmonics. Its latent phase advances at a rate in [44,164] bpm, including respiratory variation and sustained changes in effort. These descriptions specify the measurement domain. A shift in camera-to-skin distance can brighten or darken both views together. The trim moves with the camera and does not share this component. As a calibration range, expect shared skin motion on the order of 0.2 to 2 times the pulse RMS, with spatial gradients superposed. Responses can include lags up to 150 ms and quadratic distortion. The accelerometer records both rhythmic movement and broadband vibration with additive noise. The skin pulse fundamental is roughly 0.6–1% of nominal skin intensity in peak amplitude. Individual nuisance parameters and reference signals are withheld.

Time and space are sampled as supplied, without any implicit resampling, centering delay or view mirroring. The fixed acquisition groups consecutive frames from index zero into blocks of 128, right-padding only its internal last block with zero optical differences and unit normalized motion. Spatial convolution uses zero padding. Gains already correspond to the returned samples. There is no prescribed internal window or boundary extension for submitted code.

## Optical reconstruction

`model.forward(dc, weighted, support, quality, imu, fs)` receives NumPy arrays from the fixed front end. The common optical unit is one population standard deviation of all successive raw differences across time and pixels, before padding. Axes are time, row, column where applicable.

| Input | Shape and dtype | Meaning |
|---|---|---|
| dc | (16,40) float32 | Temporal mean image in common optical units |
| weighted | (N,16,40) float32 | Next minus current exposure in common units, multiplied by the corresponding support and quality gains. Terminal frame zero |
| support | (16,40) float32 | Spatial gain in [0.015,1] |
| quality | (N,) float32 | Temporal gain in [0.08,1] |
| imu | (N,3) float64 | Acceleration in m/s² in headset coordinates, x right, y down, z forward. Includes a constant gravity component |
| fs | integer | Samples per second |

Return a finite floating NumPy array of shape (N,). Each entry through N−2 is the estimated pulse-related **optical intensity change** from sample i to i+1. The last entry must equal zero. Overall positive scale is free. Do not invert the optical sign. Both returned arrays are converted to float64.

The fixed `sensor.integrate` defines the downstream waveform exactly. Its first integrated value is zero, each increment advances one sample, and a linear trend is removed. It reverses polarity and applies a zero-phase fourth-order Butterworth bandpass with edges 0.5 and 2.8 Hz using SciPy `filtfilt` defaults (odd reflection, 27 samples at each end). The resulting blood-volume pulse (BVP) must be finite with finite nonzero standard deviation over [3,57) s.

## Rate reports

`post_process.track(bvp, fs)` receives only that float64 BVP vector of length N and the integer sample rate. Return a finite floating NumPy array of shape (27,) in bpm. Report centers are the even seconds 4, 6, …, 56 in order. Every estimate must lie in [40,170] bpm. Each reference rate is the arithmetic mean of the latent instantaneous bpm samples in [center−2, center+2) s, equivalently the phase advance over four seconds converted to bpm. Full-record processing is allowed for both functions.

## Grading

There are 12 hidden regimes with eight independent captures each, four at each sampling frequency. For waveform metrics, crop both waveforms to [3,57) s. The reference is the latent blood-volume signal including its harmonics and amplitude variation, filtered over the entire record using a fourth-order 0.5–2.8 Hz Butterworth bandpass in SciPy second-order sections with default forward-backward filtering (SciPy `sosfiltfilt`, odd reflection, 27 samples at each end). Let Z mean subtract the cropped mean and divide by the cropped population standard deviation. Use e = Z(estimated BVP) − Z(reference BVP), without sign or lag alignment. Let d be the vector of 27 reported rates minus their references. Compute these five errors **per capture**.

| Error | Definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Wave | Square root of mean(e²) | 0.08 | 0.111 |
| Burst | Split e in order into 18 contiguous three-second blocks. Take the 90th percentile of their individual root mean squares using linear interpolation at sorted zero-based index 15.3 | 0.1 | 0.146 |
| Motion | Maximum absolute mean of the elementwise product of e and a standardized, shifted acceleration axis, as defined below | 0.01615 | 0.025 |
| Rate | Mean absolute d in bpm | 0.114 | 0.19 |
| Change | Mean absolute successive difference of d over all 26 intervals in bpm | 0.164 | 0.274 |

For Motion, filter each full acceleration axis with the same second-order sections and forward-backward operation as the reference. For each integer k from −fs/5 through +fs/5 inclusive, shift by k samples with `numpy.roll`, then crop to [3,57) s and apply Z. Positive k moves samples toward higher indices with wraparound. Take the maximum over all three axes and all these shifts. Only the value matters for ties. This measures motion remaining in the error, even when real pulse and acceleration are correlated.

Average each error arithmetically across the eight captures for a regime, then equally across regimes for the pooled value. Compare unrounded float64 values. Two repeated captures must reproduce both returned vectors exactly after conversion and have no extra weight. A score of 1 requires all five pooled limits and all five limits in every regime, inclusive, with valid outputs for every capture and all interface and physical constraints satisfied. All other outcomes score 0.
