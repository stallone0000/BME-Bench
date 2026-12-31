# Reconstruction on a switched sleep recorder

## Integration

Work in `/workspace`. Change the body of `PSG_Encoder.encode` in `model/PSG_Encoder.py`. Keep the declaration and every byte before that declaration unchanged. You can append helpers and add your own Python modules. The installed package initializer, masks, losses, decoder and encoder prefix are checked byte for byte. Keep the supplied model path intact. There is no scoring of alternative executables, waveform files or monkey patches. Use only the supplied inputs and local numerical libraries. Do not inspect the verifier, its files, other processes or seeds, modify the harness or use external data.

The verifier constructs one CPU `PSG_Encoder().eval()` and calls it in inference order under `torch.no_grad()` on twelve batches, one per regime. Results must be deterministic and finite. Work within two CPU cores, 3 GiB total working memory including the harness and 600 s for the entire verification. There is no runtime bonus. Imports of additional local helpers should work with `/workspace` on the Python search path. No checkpoint is supplied. The convolution and attention layers start untrained, and their use inside the editable method is optional.

## Layout and clock

A batch contains B independent 30-second epochs, B = 144 in verification and 1 in the smoke check. Each has two banks, indexed 0 and 1. Bank row r = 2b + a is bank a of epoch b. All inputs are CPU float32 tensors. The model receives x and mask of shape (2B,5,3000), and witness of shape (2B,3000). The installed forward method delivers the following arguments to encode.

* `patches` has shape (20B,5,300). Row 10r+i contains x[r,:,300i:300(i+1)].
* `mask` and `witness` retain their original shapes. The mask is binary and constant per channel per patch. Bank 0 sees exactly three channels and bank 1 sees their complement. Each bank sees each channel in at least two patches in scored data. A masked entry in x is exactly zero. A measured zero is valid data.
* Return a contiguous CPU float32 tensor (20B,5,240), same row order. The installed forward packs it into (2B,5,2400) with coefficient k of patch i at 240i+k. Entries on invisible channels are ignored after decoding but must also be finite.

All indices start at zero. Sample t is at t/100 seconds and there are no gaps, overlaps, inter-bank offsets or resampling. Patch i occupies [3i,3i+3) seconds. The two witness traces are continuous over the whole epoch, including across patch edges. This is offline reconstruction. Both banks and all times of the epoch are available. Epochs have no shared time origin or continuity. Do not carry filter state between epochs. No extrapolated samples are scored.

## Sensor domain

The clean target X has five channels in order, right central EEG, left central EEG, left EOG, chin EMG and nasal airflow. Each clean channel is centered by its own 30 s median and divided by its population standard deviation over those 3000 samples before pickup is added. All values are dimensionless. Normalization is per lead, never per patch. Positive airflow is the positive half-cycle of the pressure trace. Polarity matters in all channels.

These synthetic traces span waking and multiple sleep states. The two scalp leads have shared and private activity, mostly 0.5–30 Hz, with varying slow waves, alpha activity, spindle packets and faster arousal activity. Eye excursions and cortical pickup coexist on EOG, principally below 4 Hz for the ocular component. Chin energy is concentrated around 16–38 Hz with changing tone and bursts. Flow has a variable respiratory rhythm around 0.15–0.4 Hz, harmonic content, small fluctuations up to about 3 Hz and possible sustained attenuation and recovery. These are typical bands, not strict cutoffs. Bursts and transitions may cross patch boundaries. Some disturbances occur in physiological bands.

Each bank has its own continuously observed, unit-standard-deviation interference monitor. It includes broadband electrical noise and may exhibit strong spectral coloration, pulsatile motion, tones and transients. It is not a clean physiology lead. On observed entries the measurement is the sum of clean physiology, pickup and independent white sensor noise (standard deviation 0.04–0.10). The pickup has these physical properties.

* A bank has a common linear impulse response to its monitor. The response stays fixed for the epoch, including during disconnection of any one lead. Its output couples to each lead with a separate unknown signed scalar, also constant over the epoch. The response support lies within lags −3 through +8 samples, inclusive. Lag d refers to witness sample t−d, zero outside the epoch. The monitor has its own sensing delay, allowing negative relative lags. Paths can have several lobes. Unmodulated pickup RMS is typically 0.6–2.7 in channel units.
* A common time-varying sensitivity on each bank multiplies the pickup **after** that response. It does not scale the physiology or sensor noise. It stays positive, near unity on average, with substantial smooth variation mainly below 0.8 Hz and possible rapid contact changes. It need not reset at patch edges. The two banks can drift independently. Neither paths nor sensitivities are supplied. There is no quiet calibration interval.

## Fixed receiver

The receiver runs the supplied two linear layers per patch with zero biases, identity channel projection and the 300 by 240 matrix returned by `model.PSG_Decoder.synthesis()`. At local sample j, column k is cos(π(j+1/2)k/300) times sqrt(2/300) for k>0 or sqrt(1/300) for k=0. Synthesis is independent across patches, with no overlap, window, extra padding, clipping or normalization. The verifier multiplies each decoded bank by its own mask. Call these arrays R0 and R1, and their sum Y. The clean bank targets T0 and T1 are X multiplied by the same masks. All comparisons are on the original clock.

## Scoring

Every limit below is inclusive. Within each regime all epochs have equal weight. Pool each column by the arithmetic mean of the twelve regime scores. Both the pooled and every single-regime limit must hold for **every** column.

* **Neural** is the mean squared error between Y and X over all epochs, all samples and channels 0–2 with equal weights.
* **Chin** and **Flow** are the corresponding mean squared errors on channels 3 and 4 respectively.
* **Shape** is the mean of `sim_loss(Ta,Ra)` for the two banks with the shipped defaults. Per epoch, bank and channel this is 0.01 times the mean squared error over all 3000 entries plus 10 times one minus the cosine similarity (the factor 10 multiplies the entire cosine loss). Use the whole masked trace including zeros. The cosine denominator is the product of the two L2 norms, each floored at 1e-8. Average equally.
* **Contrast** measures distortion of the patch relationships. For a bank pair V and ordered distinct patch indices i,j in the same epoch, flatten each 5 by 300 patch channel first in row-major order. Let A be V0 patch i, P be V1 patch i, and Q be V0 patch j. Define H(V,i,j) = max(0, d(A,P) − d(A,Q) + 0.5), with d(u,v) the L2 norm of u−v+1e−6 (epsilon added to each component). Average |H(R,i,j)−H(T,i,j)| over epochs and all 90 ordered pairs. This uses `loss_cont(..., detail=True)` before reduction. Do not swap anchor banks.

For the airflow safeguard, compute uncentered RMS over each 300-sample flow patch. For **every** ordered pair in the same epoch with true RMS at most 0.25 in the first patch and at least 0.90 in the second, Y must have strictly smaller flow RMS in the first than in the second. A tie fails. No constraint is added if no such pair exists.

The installed PyTorch CPU operators on float32 data define the numerical results, with float64 for flow RMS, the mean of the first three channel errors and pooling regime scores. No rounding or tolerance is applied before comparisons. Any invalid tensor, nonfinite reconstruction, airflow reversal, timeout, failed integrity check or missed limit yields zero. Otherwise reward is one. This is a synthetic reconstruction benchmark with no diagnostic use.

| Scope | Neural | Chin | Flow | Shape | Contrast |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.00569 | 0.00512 | 0.00440 | 0.0287 | 0.0306 |
| Each regime | 0.01012 | 0.00915 | 0.00813 | 0.050 | 0.0424 |
