# Interface and evaluation

## Scope

Each of twelve independent sites supplies aligned, synthetic ten-second surface ECGs. All cases are offline. The entire current recording is available to restoration. The entire current site of restored beats is available to encoding. Carry no information across sites. Work deterministically on CPU with the installed packages and two threads. Keep total resident use within 3 GiB. The verifier has 600 seconds including generation, transfer, projection and scoring.

The frozen prefix of each original starter ends immediately before the first byte of its hook line (`def restore(` in ecg_data.py, `def encode(` in ecg_loss.py). Preserve these prefixes, reader.py and stream.py byte for byte. Replace either suffix from that original insertion point to EOF. Module imports and helpers may appear there before or after the new hook. Keep each hook as a top-level function beginning with the same literal marker at column zero. Keep the existing pipeline intact. Use only the documented inputs, no external data, test access, global handoff between hooks, process manipulation or changes to fixed functions. Reserve stdout for stream.py. An exception, malformed result, failed integrity check or incomplete run earns zero.

## Recording interface

`restore(raw, standardized, marks)` runs once per recording.

* raw is a read-only float32 array with shape (12,2500) in mV. Channels are I, II, III, aVR, aVL, aVF, V1 through V6 in order. Time increases to the right. Column n is n/250 seconds from the start of the recording. There is no resampling or channel permutation. Exact zero runs may indicate lost contact. Values are finite. Channel gain, baseline displacement, local transients, muscle interference and line pickup can vary across the suite.
* standardized is the float32 array of the same shape produced from raw by preprocess_ecg_250hz in ecg_data.py. It is dimensionless. The supplied code fixes the order of operations, odd extension, filter pad lengths, and population standard deviations. This is an auxiliary view. The target retains the clean physical scale.
* marks is a read-only, strictly increasing int64 vector of B ventricular fiducials on that same zero-based sample clock. Graded recordings have B = 10. Each mark is the prescribed center of the principal depolarization component, even if a different deflection dominates a particular lead. All windows lie inside the record. The inclusive index bounds are marks[0] ≥ 90 and marks[9] ≤ 2380. The latter leaves at least 120 columns counting the marked column. Windows do not overlap. Do not shift or reorder beats.
* Return a real floating NumPy array of shape (B,12,156). Entry (b,l,k) estimates the clean sample in mV for lead l at index marks[b] + k − 60, k = 0 through 155. This includes both endpoints from −240 through +380 ms. No padding, extrapolation, scoring alignment, renormalization or trimming is applied. The truth is the underlying beat before channel gain and artifacts, with zero isoelectric reference. It includes atrial activity, ventricular depolarization and repolarization. Timing, amplitude, electrical direction and duration can vary within a record. Recover every beat individually.

The acquisition gain multiplies each clean lead before additive interference and contact loss. It is constant over the recording and can change between recordings. All V1–V6 channels and at least four of the six limb channels have gain exactly 1. The remaining limb gains lie in [0.5, 2], with unknown locations and no required reciprocal pairing. There is no additional common multiplier. This majority of calibrated limb channels fixes the absolute limb scale. Anatomical differences in precordial amplitudes are part of the clean signal. The standardized view supplies no independent gain reference.

All restored samples, including support beats, must be finite, within [−5,5] mV, and obey each of these identities at every sample to absolute error at most 0.00001 mV after float64 conversion.

    III = II − I
    aVR = −(I + II)/2
    aVL = I − II/2
    aVF = II − I/2

## Site interface

`encode(beats)` receives a float64 copy of the stacked outputs, shape (N,B,12,156). Each scored site has N = 144 recordings. Separate interface checks may use smaller batches with the same sample clock and bounds. On repeat evaluation of the same site in a fresh process after another batch, shapes must agree and every restored sample and descriptor must agree to absolute tolerance 0.000001. For scored sites, rows 0 through 53 are support, and rows 54 through 143 are query. Only restored waveforms are provided to this function. Return a tuple (frontal, conduction) of real floating NumPy matrices with N rows in input order, each with 1 to 96 columns. Dimensions may differ between fields. Entries must be finite within [−10,10]. The smoke batch has smaller dimensions and exercises only the interfaces.

The first matrix represents frontal electrical axis. Canonical statement IDs 0, 1, 2 correspond respectively to left deviation, ordinary axis and right deviation. The reference uses the underlying nominal frontal direction, measured from positive I toward the positive inferior axis (aVF divided by √0.75 in orthogonal coordinates), with angles below −30 degrees left, above +90 right, and both boundary values ordinary. Directions are within [−90,+180] degrees. The second matrix represents conduction morphology. IDs 0, 1, 2 correspond to narrow complex, right bundle pattern and left bundle pattern. Nominal narrow duration is below 120 ms. Broad patterns have nominal duration at least 120 ms with predominantly positive terminal right precordial forces for right bundle and positive terminal lateral forces for left bundle. Reference statements describe the whole recording's generating phenotype. Beat variability may cross nominal boundaries. These are phantom conventions.

Each support recording has one expert and one machine statement per field. The fixed reader alone sees these pairs. Machine statements may differ systematically from the expert across sites. Neither query report is used for fitting. The evaluator calls reader.predict independently for each field with its descriptor matrix cast to float64, support expert IDs and support machine IDs. The public implementation in reader.py and paired_loss in ecg_loss.py define the exact projection, objective, initialization, regularization and stopping rules. Each expert statement is a positive and each differing machine statement is a negative belonging to that recording. The returned three-column probabilities are used directly. There is no discrete prediction or tie breaking.

## Grading

Use query rows only for the five quantitative scores. Within each site, let Y and X denote estimated and clean beat stacks converted to float64. For an index set J, relative error is the Euclidean norm of (Y − X) restricted to J divided by the Euclidean norm of X restricted to J, flattening over all query recordings, beats, leads and selected samples. All denominators are positive.

* QRS error uses indices 42 through 80 inclusive.
* Surrounding-wave error uses the union of 0 through 41 and 81 through 155 inclusive, with one joint norm.
* Slope error uses that same relative error definition on first differences within the QRS. Use sample k+1 minus sample k for k from 42 through 79 inclusive, in both estimate and truth. No differences across leads, windows or beats.
* Correction credit is the arithmetic mean probability assigned to the expert statement over all query (recording, field) pairs where machine and expert differ.
* Confirmation credit is the same mean over pairs where they agree. Each pair has weight one within its subset. Both subsets are populated at each site.

Pooled scores are the unweighted arithmetic means of the twelve site scores. All comparisons are inclusive and use unrounded values.

| Score | Pooled | Every site |
|---|---:|---:|
| QRS error | ≤ 0.066 | ≤ 0.082 |
| Surrounding-wave error | ≤ 0.112 | ≤ 0.123 |
| Slope error | ≤ 0.098 | ≤ 0.113 |
| Correction credit | ≥ 0.810 | ≥ 0.793 |
| Confirmation credit | ≥ 0.807 | ≥ 0.794 |

Reward is 1.0 exactly when every interface and physical check passes and all five pooled and all sixty site comparisons pass. Otherwise reward is 0.0.
