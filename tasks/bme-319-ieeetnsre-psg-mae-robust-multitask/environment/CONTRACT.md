# Reconstruction on a switched sleep recorder

## Integration

Work in `/workspace`. Change the body of `PSG_Encoder.encode` in `model/PSG_Encoder.py`. Keep the declaration and every byte before that declaration unchanged. You can append helpers and add your own Python modules. The installed package initializer, masks, losses, decoder and encoder prefix are checked byte for byte. Keep the supplied model path intact. There is no scoring of alternative executables, waveform files or monkey patches. Use only the supplied inputs and local numerical libraries. Do not inspect the verifier, its files, other processes or seeds, modify the harness or use external data.

The verifier constructs one CPU `PSG_Encoder().eval()` and calls it in inference order under `torch.no_grad()` on twelve batches, one per regime. Results must be deterministic and finite. Work within two CPU cores, 3072 MiB peak resident memory for the verification process including the harness (Linux VmHWM), 570 s for the verifier Python process and 600 s for the entire verification. There is no runtime bonus. Imports of additional local helpers should work with `/workspace` on the Python search path. No checkpoint is supplied. The convolution and attention layers start untrained, and their use inside the editable method is optional.

## Layout and clock

A batch contains B independent 30-second epochs, B = 120 in each scored batch, 1 or 2 for interface probes. Each has two banks, indexed 0 and 1. Bank row r = 2b + a is bank a of epoch b. All inputs are CPU float32 tensors. The model receives x and mask of shape (2B,5,3000), and witness of shape (2B,3000). The installed forward method delivers the following arguments to encode.

* `patches` has shape (20B,5,300). Row 10r+i contains x[r,:,300i:300(i+1)].
* `mask` and `witness` retain their original shapes. The mask is binary and constant per channel per patch. Bank 0 sees exactly three channels and bank 1 sees their complement. Each bank sees each channel in at least two patches in scored data. A masked entry in x is exactly zero. A measured zero is valid data.
* Return a contiguous CPU float32 tensor (20B,5,240), same row order. The installed forward packs it into (2B,5,2400) with coefficient k of patch i at 240i+k. Entries on invisible channels are ignored after decoding but must also be finite and count against telemetry.

All indices start at zero. Sample t is at t/100 seconds and there are no gaps, overlaps, inter-bank offsets or resampling. Patch i occupies [3i,3i+3) seconds. The two witness traces are continuous over the whole epoch, including across patch edges. This is offline reconstruction. Both banks and all times of the epoch are available. Epochs have no shared time origin or continuity. Do not carry filter state between epochs. No extrapolated samples are scored.

A separate fresh encoder is probed on a two-epoch batch, a repeat, the same epochs exchanged and the first epoch alone. Maximum absolute difference in packed output must be at most 1e-5 for replay and corresponding epochs. Single-epoch probes include a measured patch of zeros and clean masked input without any disturbance or noise. Shape, dtype and finiteness still apply. Only scored batches face quality and rate limits. The public smoke check uses arbitrary tensors.

## Transmitter

Each nonzero float32 coefficient consumes one indexed word. Positive and negative zero cost nothing. Count all coefficients from **both** banks and all channels, including masked channels, before decoding. The combined payload for patch index i in one epoch must fit **570 words**. The sum over the ten indices of that epoch must fit **5000 words**. No borrowing across epochs. These hard limits model the peak packet size and the sustained link capacity. The receiver sees the full dense tensor with unsent locations set to zero.

## Sensor domain

The clean target X has five channels in order, right central EEG, left central EEG, left EOG, chin EMG and nasal airflow. Each clean channel is centered by its own 30 s median and divided by its population standard deviation over those 3000 samples before pickup is added. All values are dimensionless. Normalization is per lead, never per patch. Positive airflow is the positive half-cycle of the pressure trace. Polarity matters in all channels.

These synthetic traces span waking and multiple sleep states. The two scalp leads have shared and private activity, mostly 0.5–30 Hz, with varying slow waves, alpha activity, spindle packets and faster arousal activity. Eye excursions and cortical pickup coexist on EOG, principally below 4 Hz for the ocular component. Chin energy is concentrated around 16–38 Hz with changing tone and bursts. Flow has a variable respiratory rhythm around 0.15–0.4 Hz, harmonic content, small fluctuations up to about 3 Hz and possible sustained attenuation and recovery. These are typical bands, not strict cutoffs. Bursts and transitions may cross patch boundaries. Some disturbances occur in physiological bands.

Each bank has a continuously observed, centered, unit-standard-deviation electrical monitor. The two traces may be partially correlated. They include broadband noise and can also contain in-band coloration, pulsatile motion, tones and transients. On a visible entry of bank a and lead c the sample equals

`X[c,t] + beta[a,c] * g[a,t] * U[a,t] + lambda[a,c] * V[t] + noise[a,c,t]`.

* U is the sum of two monitor responses, rescaled to unit RMS. Each monitor has a distinct unknown linear impulse response to each receiving bank. Support is within lags −3 through +8 inclusive, with lag d reading monitor sample t−d and zero outside the epoch. Paths may ring and have multiple lobes. The other monitor's contribution before the common rescaling has roughly 0.18–0.58 times the standard deviation of the local contribution. Paths stay fixed throughout the epoch. Signed beta is constant with magnitude 0.60–2.65.
* Positive g multiplies the combined response, shared across the receiving bank. Mean sensitivity is 0.95–1.05. Its substantial variation is mainly below 0.8 Hz, with possible rapid contact changes and surges. Neither g nor the impulse responses reset on switching.
* V is a single unmonitored common-return disturbance, independent of both monitors and the clean sources given the regime. It combines broadband random fluctuations and a colored component that may overlap breathing, cortical or muscle bands. Its variance drifts and can surge for fractions of a second to several seconds. Its epoch RMS is 0.17–0.38. Each bank and lead combination has its own unknown constant signed coupling lambda of magnitude 0.65–1.40. The same lead may therefore see a different amplitude and polarity on switching. V persists across switches and is unaffected by g.
* Independent additive white Gaussian sensor noise has a common within-epoch standard deviation of 0.04–0.10. There is no calibration interval. Sleep state, spectral mix, couplings, sensitivities, noise level and regime labels are unavailable. Batches vary in sleep-state mixture, attenuation and burst prevalence, monitor spectra, interference, drift, noise and switching balance.

## Fixed receiver

The receiver runs the supplied two linear layers per patch with zero biases, identity channel projection and the 300 by 240 matrix returned by `model.PSG_Decoder.synthesis()`. At local sample j, column k is cos(π(j+1/2)k/300) times sqrt(2/300) for k>0 or sqrt(1/300) for k=0. Synthesis is independent across patches, with no overlap, window, extra padding, clipping or normalization. The verifier multiplies each decoded bank by its own mask. Call these arrays R0 and R1, and their sum Y. The clean bank targets T0 and T1 are X multiplied by the same masks. All comparisons are on the original clock.

## Scoring

Every limit below is inclusive. Within each regime all epochs have equal weight. Pool each column by the arithmetic mean of the twelve regime scores. Both the pooled and every single-regime limit must hold for **every** column.

* **Neural** is the mean squared error between Y and X over all epochs, all samples and channels 0–2 with equal weights.
* **Chin** and **Flow** are the corresponding mean squared errors on channels 3 and 4 respectively.
* **Shape** is the mean of `sim_loss(Ta,Ra)` for the two banks with the shipped defaults. Per epoch, bank and channel this is 0.01 times the mean squared error over all 3000 entries plus 10 times one minus the cosine similarity (the factor 10 multiplies the entire cosine loss). Use the whole masked trace including zeros. The cosine denominator is the product of the two L2 norms, each floored at 1e-8. Average equally.
* **Contrast** measures distortion of the patch relationships. For a bank pair V and ordered distinct patch indices i,j in the same epoch, flatten each 5 by 300 patch channel first in row-major order. Let A be V0 patch i, P be V1 patch i, and Q be V0 patch j. Define H(V,i,j) = max(0, d(A,P) − d(A,Q) + 0.5), with d(u,v) the L2 norm of u−v+1e−6 (epsilon added to each component). Average |H(R,i,j)−H(T,i,j)| over epochs and all 90 ordered pairs. This uses `loss_cont(..., detail=True)` before reduction. Do not swap anchor banks.

For the airflow safeguard, compute uncentered RMS over each 300-sample flow patch. For **every** ordered pair in the same epoch with true RMS at most 0.25 in the first patch and at least 0.90 in the second, Y must have strictly smaller flow RMS in the first than in the second. A tie fails. No constraint is added if no such pair exists.

The installed PyTorch CPU operators on float32 data define the numerical results, with float64 for flow RMS, the mean of the first three channel errors and pooling regime scores. No rounding or tolerance is applied before comparisons. Any telemetry overrun, invalid tensor, nonfinite reconstruction, airflow reversal, timeout, failed integrity check or missed limit yields zero. Otherwise reward is one. This is a synthetic reconstruction benchmark with no diagnostic use.

| Scope | Neural | Chin | Flow | Shape | Contrast |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.0115 | 0.0118 | 0.00271 | 0.0535 | 0.0618 |
| Each regime | 0.0148 | 0.0148 | 0.00497 | 0.0664 | 0.0890 |
