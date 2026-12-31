# Acquisition and evaluation contract

## Scope

This is a synthetic, offline signal-recovery benchmark. It does not test a clinical device or make decisions about patients. A calibrated three-component equivalent cardiac dipole is observed by a twelve-lead recorder. The task is to distinguish physiological shape changes from interference, including a smooth source-space displacement. Deliver a displacement estimate and a cardiac vector sequence. Both must refer to the original clock.

## Integration

Work in `/workspace`. Replace the final `raise NotImplementedError` in each of these two files. Preserve all bytes preceding that line, including the method docstring. Put imports inside the method or after it. Helper definitions may follow the method in the same file.

* In `clinical_ts/data/time_series_dataset_transforms.py`, implement `VectorTransform.estimate(self, leads)`. Attributes `self.field` and `self.triggers` are the calibration and clock. Return a pair `(apparent, baseline)` in the calibrated vector frame. The first array represents the source including displacement and is an intermediate for the dataset. The second is the displacement alone.
* In `clinical_ts/data/time_series_dataset.py`, implement `TimeSeriesDataset.reconstruct(self, apparent, baseline, field, triggers, leads)`. Return the cardiac vector `heart` excluding displacement. The arguments are the two preceding outputs and the original inputs for this record. Do not modify any argument.

The evaluator uses a fresh transform and dataset object per record in a persistent Python process. It calls `pipeline.restore` with the two edited modules. Only those modules, the supplied fixed pipeline, probe, model files and weights are installed for evaluation. The fixed files and the two preserved prefixes are checked by digest. The evaluator uses a separate clean copy for downstream measurements. Changing the model, replacing framework entry points or bypassing these methods is outside the interface.

Use installed libraries including NumPy, SciPy and CPU PyTorch. Use deterministic per-record computation with no cross-record information, external data, subprocesses, file access to evaluator data, network, or writing to stdout. Do not inspect the evaluator or process environment for answers. Use at most two CPU threads and use less than 3 GiB combined memory. The entire verification, including generation and frozen inference, has 600 seconds.

## Input and coordinates

* Each record contains exactly 1000 simultaneous samples at 100 Hz. Index zero is time zero and sample i is at i/100 seconds. The ten-second interval is half open. There is no wrapping, pre-roll, delayed lead or sample outside the record. This is offline inference. All samples of the current record may be used. No history, future records or latency allowance are provided. There is no required internal padding. Scoring uses only real in-record indices, with no edge exclusions, lag fitting or rescaling.
* `leads` is a read-only float64 NumPy array of shape (1000,12) in mV. Columns are I, II, III, aVR, aVL, aVF, V1 through V6. NaN means unavailable, including simultaneous gaps. Every evaluated record contains missing and observed values. There are no infinities. Measurements are rounded only by floating-point arithmetic. Missing cells are scored against the same latent waveform as observed cells.
* `field` is read-only float64 (12,3), dimensionless and full column rank for the complete montage. Its rows are projections onto the ordered X, Y, Z axes (leftward, inferior, posterior). A row vector v in mV projects as `v @ field.T`. There is no implicit normalization, gain, offset, axis permutation or intercept. The limb geometry obeys III = II − I, aVR = −(I + II)/2, aVL = I − II/2 and aVF = II − I/2 before channel corruption. Individual observed subsets may be ill-conditioned or rank deficient.
* `triggers` is a one-dimensional read-only int64 array of unique, increasing, zero-based sample indices. Each marks the central depolarization fiducial of one beat, even for atypical morphology. It need not be a voltage maximum. Every simulated beat has one exact trigger. Events near the ends may have only part of their waveform present. Every record has at least two beats. Beats may cross network crop boundaries.

## Signal family

Let C and D be the hidden (1000,3) cardiac and displacement vectors. The reference ECG is Y = C @ field.T. Before erasure the recorder sees Y + D @ field.T plus additional interference. D includes the constant offset and smooth sub-Hz wander. It excludes tremor, independent lead noise, line interference and electrode transients. These latter terms can be spatially coherent or lead specific. Missingness can overlap transients or complexes. Calibration and beat timing are independent of these faults.

The clean signal is an additive vector waveform with an isoelectric zero. Expect adult-like rhythms with changing beat intervals, atrial deflections when present, signed multiphasic depolarization, a possible ST displacement and broad repolarization. Amplitude, direction, timing and width vary. Broad, differently oriented beats can have discordant repolarization. Successive beats may have unequal T waves. The clean reference retains these variations and any overlapping tails. It has no imposed zero sample mean. A constant baseline and a sustained physiological deflection have different targets. No particular parametric waveform or distribution of faults is guaranteed to the solver.

## Outputs and hard limits

All three arrays are finite NumPy float64 of shape (1000,3) in mV. Each component must have magnitude at most 8 mV. The apparent vector has no separate accuracy score. For every record the following constraints apply to the returned baseline B and heart H.

* Only the calibrated projection X = H @ field.T is evaluated as the restored ECG. This enforces the physical lead identities at all samples, including gaps.
* The maximum absolute first difference of B across any two consecutive samples in any component must be at most 0.0345 mV per sample. There is no difference across record boundaries.
* The median of `abs(leads - X - B @ field.T)` over all finite input cells jointly must be at most 0.063 mV. Use the mean of the two central values for an even count.

Any invalid result, integration failure, exception, timeout or hard-limit violation fails the task.

## Losses

For each record compute the following five scalar losses. Absolute differences are elementwise. Each mean uses all indicated entries with equal weight.

1. Displacement error is mean |B − D| over 3000 entries.
2. Complex error is mean |X − Y| across all twelve leads at samples i where −7 ≤ i − r ≤ 7 for some trigger r.
3. Repolarization error is mean |X − Y| across all twelve leads at samples i where 8 ≤ i − r ≤ 40 for some r.
4. Gap error is mean |X − Y| over the cells where the input is NaN.
5. Measurement drift is the mean absolute difference of the five record outputs of `probe.measure` on X and Y. These are dimensionless standardized estimates of nominal RR, complex width, QT and frontal depolarization and repolarization axes. Compare the raw standardized outputs, with no circular wrapping or inverse normalization. This measures preservation of clean predictions, independent of their error against phantom parameters.

Each timing mask is a union intersected with indices 0 through 999. No sample is counted twice within a mask. Masks are independent, so a cell may contribute to several losses. Missing cells participate fully in both timing masks.

The authoritative downstream mapping is supplied in `probe.py` and `parameters.json`. It consumes unscaled mV in the given order, with the four disjoint intervals [0,250), [250,500), [500,750), [750,1000). Each crop is processed independently in float32 evaluation mode. Record outputs are the arithmetic means of the four prediction vectors in float32. The evaluator uses consecutive batches of 16 records, interleaving clean then restored for each, and promotes outputs to float64 before subtraction. Other scoring operations use float64.

## Acceptance

There are 12 hidden acquisition and morphology regimes with 96 independent records each. For each loss, form the arithmetic mean of the record losses in each regime. The pooled value is the unweighted mean of the twelve means. The worst value is their maximum, separately for each column. Ties have the same loss and require no regime selection. No record weighting by mask size or dropping difficult cases is allowed. All ten comparisons use inclusive upper limits without rounding or extra tolerance.

| Loss | Pooled | Worst regime |
| --- | ---: | ---: |
| Displacement (mV) | 0.0049 | 0.0071 |
| Complex (mV) | 0.0094 | 0.0122 |
| Repolarization (mV) | 0.0082 | 0.0126 |
| Gap (mV) | 0.0073 | 0.0100 |
| Measurement drift | 0.0340 | 0.0491 |

Reward is 1.0 only if every requirement passes and 0.0 otherwise. The single smoke record checks shapes and execution only.
