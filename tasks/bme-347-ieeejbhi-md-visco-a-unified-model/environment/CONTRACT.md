# Recovering two missing channels from a gated optical pulse

This is a simulated, patient-calibrated, offline waveform conversion problem. Each call contains one subject. A library acquired under good contact provides simultaneous photoplethysmogram (PPG), single-lead electrocardiogram (ECG) and arterial blood pressure (ABP). At deployment only PPG and the monitor's beat period remain. Recover the normalized ECG and the absolute ABP waveform for every query beat. No query target or pressure reading is available.

## Data and time

`converter.convert(record)` receives a dictionary of NumPy float64 arrays and makes CPU torch.float64 copies. Graded calls use M = 160 calibration beats and N = 80 consecutive query beats. The small smoke call uses fewer rows. All indices start at zero.

|Key|Shape|Meaning|
|---|---|---|
|`cal`|M × 96|Optical pulse in relative units, approximately unit excursion with small measurement noise|
|`bank`|M × 2 × 96|Paired targets for the same calibration rows, channel 0 ECG independently min–max scaled to [0,1], channel 1 ABP in mmHg|
|`cal_rr`|M|Calibration beat periods in seconds|
|`observed`|N × 96|Deployment PPG in arbitrary sensor units. NaN indicates missing contact|
|`rr`|N|Deployment beat periods in seconds, available even during contact loss|

All periods lie in [0.8,1.12] seconds. A period describes the cycle ending at the current optical gate. Row zero has its own period even though the preceding gate is outside the record. Each row has a fixed 125 Hz sampling clock. Sample k is at (k − 36) × 8 ms relative to that beat's optical foot gate, from −288 through +472 ms inclusive. The same gate applies to all channels, including the hidden reference. The R wave usually precedes pressure onset, which precedes the optical rise. Gates are supplied by the acquisition system and remain fixed even on missing beats. The period is metadata, never a sample count. Rows are separate windows with no padding, overlap, periodic extension or scored samples between windows. No shift, lag compensation, cropping or time rescaling is applied for scoring.

Calibration rows are unordered. They span the subject's operating range and have no one-to-one correspondence to query beats. Query rows are in forward time and may all be used for any prediction in this call. Do not carry information across calls. All samples count, including edges, short contact gaps and completely missing beats. Only `observed` can contain NaNs. No input has infinities.

The phantoms vary across subjects. Vascular tone, ventricular drive and cycle length can vary together or independently. Within a subject the calibration and query share the same physiological relationships. Changes in these factors affect pulse rise, reflected waves, transit delays, electrical timing, arterial morphology and pressure range. Query physiology can evolve gradually or change abruptly. Optical contact can add an unknown positive gain, offset, baseline slope, local motion transients, oscillatory disturbance, noise and missing intervals. Their changes need not coincide with physiological changes. Optical amplitude is not calibrated in mmHg. The simulator equations and stress settings are withheld.

## Integration and outputs

Implement both marked regions between the `# BEGIN EDIT` and `# END EDIT` lines. Keep those lines, all text outside them, and `converter.py` unchanged. The verifier checks the fixed source and requires both regions to change. Additional Python modules in /workspace are allowed. Import helpers inside the editable regions. The single public check is `python3 smoke.py` in /workspace. It checks interface compatibility only.

1. In `approximation.py`, `Approximation.coefficients(self, batch)` receives the record tensors plus `x`, an alias of `observed`. Return W with shape N × M. W[i,j] is the signed synthesis weight of calibration row j for query i. The same W drives both domains. Each row must sum to 1 within absolute tolerance 1e-8 and have sum of absolute values ≤ 3.5 + 1e-8. You may add entries under new batch keys to convey intermediate data to the pressure head. Treat all inputs as read-only.
2. In `refinement.py`, `Refinement.pressure(self, batch)` receives a shallow copy of that batch with `x` replaced by the decoded normalized ABP of shape N × 1 × 96. The original optical record remains under `observed`. Return N × 2 with columns systolic S, diastolic D in mmHg. For every beat require 60 ≤ S ≤ 215, 30 ≤ D ≤ 125 and 10 ≤ S − D ≤ 100. These are simulation bounds.

All outputs must be finite CPU torch.float64 tensors. The supplied pipeline returns (W, pressure, ECG, ABP) with shapes (N,M), (N,2), (N,96), (N,96). The fixed decoder applies per-row, per-channel instance normalization to the bank (subtract the time mean, divide by the square root of population variance plus 1e-5). The two target codes select the respective normalized channels. For each, the weighted sum across calibration rows using W must have peak-to-peak range at least 1e-6 on every beat. Each resulting beat is independently scaled to [0,1] by subtracting its minimum and dividing by its range. The ECG uses this scale. The pressure transform maps 0 to D and 1 to S linearly. Both traces must agree with independent reconstruction from the original bank and returned W, S and D within 1e-7 absolute error per sample. Preserve the decoder and scaling calls. Standalone outputs are ignored.

## Evaluation

The suite has 12 equally weighted hidden regimes with 48 independent subjects each. A beat error is defined below for each metric. Each regime score is the arithmetic mean over its 3,840 beats. Pooled scores average the 12 regime scores. Each pooled score and the largest regime score in each column must meet their respective inclusive upper limits. All comparisons use unrounded float64 results.

|Metric|Beat error comparing prediction to reference|Pooled|Any regime|
|---|---|---:|---:|
|ECG MAE|Mean absolute sample difference in normalized units|0.01875|0.0212|
|R timing|8 × absolute difference of ECG maximum sample indices, ms|2.51|2.97|
|Arterial shape MAE|Mean absolute sample difference after separately min–max scaling each ABP beat to [0,1]|0.00615|0.00698|
|ABP MAE|Mean absolute sample difference in mmHg|1.67|1.96|
|Systolic MAE|Absolute difference of ABP maxima in mmHg|2.19|2.56|
|Diastolic MAE|Absolute difference of ABP minima in mmHg|1.42|1.67|

All sample operations use the entire 96-sample window. In a tie the earliest maximum wins. There is no interpolation between samples. ECG error uses the supplied decoder output directly. Pressure statistics always use the final waveform's sampled extrema. For each regime also compute the signed beat errors (prediction minus reference) for maximum, minimum and (maximum + 2 × minimum)/3 separately. Each of these three error series must have absolute mean ≤ 5 mmHg and population standard deviation ≤ 8 mmHg. These checks do not establish clinical validity.

Reward is 1.0 only when all interface, integration, physical and accuracy checks pass, otherwise 0.0. Use deterministic offline computation on CPU only. The whole verifier has 600 seconds on two CPUs. Keep total memory below 3 GiB. The grader calls the model in a single process with gradients disabled, one numerical thread and /workspace on the import path. Return tensors without printing to standard output. Do not read grader files, modify the runtime, access the network or use external data.
