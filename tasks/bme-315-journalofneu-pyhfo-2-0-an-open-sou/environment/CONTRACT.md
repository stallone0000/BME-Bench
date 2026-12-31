# Depth-contact event review

## Integration

Implement both of these functions in place.

* `utils_detector.HFOThresholdDetector.resolve(self, raw, band)` must perform event analysis and return a dictionary of batched features. Choose its internal schema.
* `utils_feature.review(features)` must turn that dictionary into the final estimates.

Only replace the files' suffixes beginning at the indented `def resolve(` and the top-level `def review(`, respectively. Preserve all bytes before those lines, including blank lines, and keep those signatures. Each file must differ from its starter. Imports inside the functions and additional helpers in the suffixes or new local modules are allowed. Keep `utils_filter.py`, `frontend.py` and `pipeline.py` byte-identical. Do not shadow dependencies, alter the acquisition path or change the execution environment. The verifier checks the fixed code and runs the supplied pipeline. An independent executable is never called.

The fixed front end selects and aligns recordings. Each of twelve independent regimes produces one batch of up to 1920 retained candidates in acquisition order. A fresh Python process invokes the two functions once per batch. This is offline inference. You may use all samples and all rows of the current batch. Rows are independent records with no shared time axis. No persistent state across batches, external data, network, test inspection, label access or metadata-based predictions. Use deterministic operations. Only the two input arrays and fixed acquisition settings carry observations. The arrays are ordinary NumPy float64, both shaped (N,3,512), in microvolts. Treat them as read-only. The process has two CPU cores, a 90 s timeout per batch and a total verification budget of 600 s including acquisition and scoring. Stay below 3 GiB total memory. The interface check exercises one row and has no quality targets.

## Signal and clock

Samples are synchronous at 2000 Hz. Column index j in a trace denotes j/2000 seconds from clip start, j = 0 through 511. The first contact (index 0) triggers review. Index 1 is adjacent and index 2 more distant, all with the same reference and polarity convention. `raw` contains measured potentials. `band` is the fixed 80–500 Hz view in the same sample coordinates. There is no correction for phase or latency between these arrays.

For clarity, `frontend.acquire` works on 768 samples per original record. Each channel has 128 samples reflected on either side excluding the endpoint itself. Forward then reverse filtering along time uses zero initial state each way. The padding is discarded. The supplied detector uses channel 0 and reports half-open intervals [a,b). Eligible interval midpoints lie within 80 samples of index 384 inclusive. Longest duration wins, then smallest absolute midpoint distance from 384, then earliest midpoint rounded up. Identical rounded midpoints give identical clips. Records without a trigger are discarded. Index 256 of the delivered clip is that rounded-up midpoint. No additional boundary samples, prehistory or future exist for inference. No output padding or wraparound is permitted. Internal numerical padding is your choice.

## What is being recovered

Each retained clip has either one genuine focal oscillatory packet or none. Roughly half contain one. Both groups can contain spikes. A genuine packet has a smooth Gaussian amplitude envelope, a locally sweeping sinusoidal carrier and arbitrary phase. Its center is an integer sample within 125 samples of index 256. Its center frequency is in the 100–450 Hz range. Carrier frequency can change by tens of Hz across the central part of the packet. Envelope standard deviation is between 8 and 22 ms and peak envelope amplitude is roughly 6–25 microvolts on contact 0. The adjacent contact sees a weaker, polarity-reversed copy. The distant contact sees much less of it, of either sign. Relative amplitudes are unknown.

An associated spike is a distinct sharp deflection of either sign with a slower opposite component and a similar focal spatial pattern. Its main component peaks within 12 ms of the packet center and has a width of several milliseconds. About half the genuine packets have one. Background deflections are possible without a spike label. Other confounders include nonstationary broadband noise, colored potentials, drift, line harmonics, spatially widespread bursts, contact transients and decaying oscillatory interference. They can coexist with a focal packet. Nuisance levels and spatial mixing vary. A widespread oscillation alone does not qualify. The spike label is evaluated only for genuine packets.

The waveform target is the isolated oscillatory component in the raw potential at contact 0, in microvolts, including phase, sign, gain and the tails outside the scored interval. It excludes spike and background. The interval target is [L,R), with endpoints at the envelope center minus and plus two envelope standard deviations in samples, each rounded to the nearest integer with ties to even. All targets fit within the clip. Trigger endpoints do not define the target.

## Output

Return a finite NumPy float64 array of shape (N,516), preserving row order. No abstentions. Every row, including rejected triggers, must obey all of these limits.

| Columns (zero-based) | Value |
|---|---|
| 0 | p, probability of a genuine focal packet, in [0,1] |
| 1 | q, probability of an associated spike conditional on a genuine packet, in [0,1] |
| 2, 3 | integer-valued l, r defining [l,r), with 0 ≤ l < r ≤ 512 and 20 ≤ r−l ≤ 300 |
| 4 through 515 | estimated waveform v at sample indices 0 through 511, absolute value at most 250 microvolts per sample |

For an artifact, the conditional estimates are still required but only p contributes to quality. A call is positive exactly when p ≥ 0.5. No tolerance or rounding is applied to submitted values. The fixed runner writes this array with NumPy's standard non-pickle format.

## Binary evaluation

Let G be all genuine rows and A all other rows in the evaluated set. Both are nonempty. Let s be the binary spike label and u the true nonzero waveform on G. All means weight rows equally within the indicated set. All five errors are minimized.

1. **Miss score** is the square root of mean (1−p)² on G.
2. **Artifact score** is the square root of mean p² on A.
3. **Spike score** is the square root of mean (q−s)² on G.
4. **Boundary error** is the mean on G of min(1, (|l−L|+|r−R|)/(R−L)).
5. **Source error** is the mean on G of min(1.5, ‖v−u‖₂/‖u‖₂), using all 512 samples.

Miss rate is the fraction of G with p < 0.5. False positive rate is the fraction of A with p ≥ 0.5. Balanced error rate is half the sum of miss rate and false positive rate. All genuine rows count toward all four genuine-row errors regardless of call. Pooled metrics concatenate all regimes before taking means. Separate limits apply to each individual regime in its predefined difficulty group. Group membership is hidden and does not change the signal or output conventions.

| Set | Miss score | Artifact score | Spike score | Boundary | Source | Balanced error rate |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | .282 | .199 | .355 | .154 | .288 | — |
| Each standard regime (6) | .425 | .185 | .347 | .164 | .314 | .122 |
| Each stress regime (6) | .425 | .281 | .519 | .199 | .362 | .122 |

Reward is 1 exactly when every integration, execution and output check passes and all applicable errors and rates are at or below their respective ceilings. Otherwise reward is 0. Comparisons use unrounded float64 results.
