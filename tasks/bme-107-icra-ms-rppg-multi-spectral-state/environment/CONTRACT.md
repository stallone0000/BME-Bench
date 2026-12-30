# Optical bench acceptance contract

The system processes independent clips offline. Each clip contains 160 registered tile frames at a nominal 30 Hz. The target clock is t = n/30 seconds for n = 0 through 159. No time shift, sign choice, magnitude rescaling or extra alignment is applied during grading.

## Integration

Replace both function bodies below, retaining their signatures. The verifier compares the Python syntax trees outside those bodies with the originals. You may add Python modules under `/workspace` and import them inside the bodies. Keep `scan.py` and `calibration.bin` byte-identical. The reader and loader are imported by name with the workspace on the Python path. No command-line submission is read.

* `loader.restore(sample)` returns P, a floating NumPy array of shape (160,4) in signed, dimensionless regional pulse units. Positive values mean increased attenuation. Include the first and last frames. Every entry must be finite and in [−3,3]. The population standard deviation of each column must be at least 0.000001 on scored clips.
* `reader.Reader.rate(self, pulse, response)` returns R, a floating NumPy array of shape (120,) in beats per minute (bpm). Entry i represents frame i+20 for i = 0 through 119. All values must be finite and in [40,200]. The method receives P and its calibrated instrument response H(P), both as float64 arrays. The instance is already calibrated. The response is a signed differential waveform of length 160 in reader units. Either or both inputs may inform the rate estimate.

The verifier calls the two functions in that order for each clip. The installed instrument independently produces H(P) between calls. Use only the supplied data and local computation. Keep the solution deterministic, independent of clip order and free of side effects on inputs, the instrument and grading machinery. Do not access the verifier, precompute case answers, or use external files or services. The worker persists across clips. Standard output is reserved for the harness. Execution uses Python 3 with NumPy, SciPy and CPU PyTorch, two CPUs and a 600 s verifier timeout for the whole suite. Keep combined working memory below 3 GiB.

## Measurement model

`sample` is a dict of NumPy arrays. Indices are zero-based. Spatial order is row from top, then column from left. Each 16 by 16 array covers the same registered surface. Channel order is red, green, blue and near infrared. Camera 0 owns the first three channels and camera 1 owns the fourth. Values are float64 except for the integer zone map.

| Key | Shape | Meaning |
|---|---|---|
| video | (160,16,16,4) | Linear sensor intensity in (0,1) where observed. Zero marks invalid measurements. |
| flat | (16,16,4) | Positive reference intensity under the calibration illumination. |
| sigma | (160,16,16,4) | Nominal noise standard deviation in milli-nepers, positive for observed samples, zero exactly where invalid. |
| sensitivity | (16,16,4) | Positive local log-attenuation sensitivity in milli-nepers per pulse unit. |
| zone | (16,16) | Regional column index in 0 through 3 for each tile. |
| shutter | (2,160,160) | Dimensionless exposure weight from target frame n to sensor frame k at [camera,k,n]. Rows are nonnegative and sum to one. |
| modes | (16,16,4,K) | Dimensionless spatial and color responses to changing illumination. K is the final array dimension. |

Let Q be the unknown clean regional pulse field, b the camera of channel c, z the zone of tile a and F its flat-field intensity in that channel. At a valid sensor sample, the calibrated log-density observation law is

    −1000 ln(video[k,a,c] / F)
      = sensitivity[a,c] Σ_n shutter[b,k,n] Q[n,z]
        + Σ_l modes[a,c,l] L[k,l] + ε[k,a,c] + contamination[k,a,c].

Here a stands for both spatial indices. Exposure acts in the linearized optical density domain. L comprises unknown coefficients in milli-nepers with unrestricted frame-to-frame variation, including energy in the cardiac band. Each mode belongs to a single camera. The nominal error ε is independent zero-mean Gaussian with the stated standard deviation. Contamination includes unflagged spatially coherent specular reflection and sporadic sensor errors. Availability and noise can vary in space, time and channel. Exposure widths and centers may drift independently. A region may lose all channels temporarily. No observation is implied by a missing sample, even if a whole frame is missing.

Each bed carries the same smoothly varying cardiac rhythm with its own fixed transit offset. The four offsets have mean zero. The target rate F₀ is the instantaneous frequency of the common fundamental at this mean arrival time in bpm. In particular, a cycle of the common phase is one beat. F₀ stays within [40,200]. The bench allows a rate trend up to 6 bpm/s plus simultaneous smooth oscillations of up to 7 bpm each below 0.45 Hz. Absolute transit offsets stay below 45 ms. The bench waveforms have a dominant sinusoidal fundamental and weaker second and third harmonics. Relative harmonic amplitudes and phases are constant within each bed for a clip. Pulse amplitude varies slowly with a shared respiratory component and regional gain variation. The imposed waveform has no added baseline, though a finite clip need not sum to zero. Both the regional shape and timing differences matter.

## Installed instrument

H(X) is exactly `reader.response_of(reader.calibrated(), sample, X)` in evaluation mode, using the original calibration and code. The canonical intensity at target frame n, tile a and band c is F exp(−sensitivity[a,c] X[n,z] / 1000). This is the synchronized, unperturbed exposure. The instrument includes its own video normalization and spectral and temporal processing. H(Q) measures the paired clean instrument response. It is distinct from the imposed pulse and from the imposed rate. The calibration is local and requires no training.

## Binary grading

There are 16 hidden regimes with three independent clips each. All clips must satisfy the interface and physical invariants. For each clip use all elements indicated below with float64 scoring. Let E(A,B) = ‖A−B‖₂ / ‖B‖₂ with the Euclidean norm over all entries. The reference norms are positive. Δ takes adjacent forward differences along time with no padding. C subtracts the four-region mean at each frame. For vectors x and y, let u and v denote their respective mean-centered versions and define ρ(x,y) = (u·v) / max(10⁻¹⁵, ‖u‖₂ ‖v‖₂). Let G[i] = F₀((i+20)/30) for the 120 requested times. D maps any length-120 vector v to the 105 entries v[i+15]−v[i] for i = 0 through 104.

| Error | Per-clip formula | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Pulse | E(P,Q) | 0.00225 | 0.00275 |
| Increment | E(ΔP,ΔQ) | 0.0034 | 0.0046 |
| Regional contrast | E(C(P),C(Q)) | 0.00415 | 0.0055 |
| Reader response | 1−ρ(H(P),H(Q)) | 0.000033 | 0.000098 |
| Rate, bpm | mean absolute value of R−G | 0.016 | 0.0215 |
| Half-second rate change, bpm | mean absolute value of D(R)−D(G) | 0.023 | 0.0325 |

Each pooled value is the arithmetic mean of the 48 per-clip errors. Each regime value is the arithmetic mean of its three errors on that axis. Every value must be finite and at or below its ceiling without rounding. Reward is 1.0 if all checks pass and 0.0 otherwise.

`python3 smoke.py` uses one flat-field fixture only for import, shape and finiteness checks. It has no pulse target. This is a synthetic bench task with no diagnostic use. Use and distribution of the software and derivatives are subject to the included LICENSE, including all Section 3.2 restrictions. All users must comply with those restrictions.
