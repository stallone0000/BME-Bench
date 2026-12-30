# Retrospective pulse review

## Execution boundary

Implement the three Python entry points below in the supplied modules. Local helper modules are allowed. The evaluator uses Python 3, NumPy, pandas and SciPy from this CPU image. It imports your files in a persistent worker with the workspace on the module path. The fixed transport in `replay.py` owns stdin and stdout. Keep that file and `audit.py` byte-for-byte intact. Diagnostics may go to stderr. No separate command or output file is consulted.

Each admission starts with one ledger call. Each retained event then gets one recording and one landmark call, in flattened group order. Windows are independent, already centered on their invocation and available in full. No chronological streaming constraint applies within a window. Only use the supplied ledger for linkage and the current window for signal analysis. Do not use event order, IDs or evaluation state to infer waveform parameters. Do not access tests, other processes, or external services. Results must be deterministic. Budget for 2 CPU cores, at most 3 GiB combined memory and 600 seconds total including verification. The main worker has 480 seconds for all admissions, including the initial linkage and validity check. A fresh worker has 120 seconds for deterministic replay of one admission. Each ledger or recording exchange must finish within 60 seconds. The overall 600-second budget still applies. All times below use seconds unless indicated.

## Clinical linkage

`waveforms.link(log)` takes a pandas DataFrame for one admission with these columns. Rows may arrive in any order. The DataFrame index has no meaning.

|Column|Meaning|
|---|---|
|event|Nonnegative integer identifier unique to an invocation within this admission|
|field|Fragment type, `open` or `review`|
|revision|Nonnegative integer version within (event, field)|
|second|Invocation time in whole UTC seconds since the Unix epoch, on open|
|kind|`alert` or `stable`, on open|
|grade|Recorded severity, 3 or 4, on review|
|reason|Case-sensitive annotation text or null, on review|

Each event has both fields. The greatest revision of each field is authoritative, including a null reason. Equal revisions are exact repeats. Ignore columns belonging to the other field. Nullable numbers can arrive as floats. Nulls may be None or NaN. Stable events are scheduled comparison samples. Every alert has already met the monitor's reporting threshold.

Return four equal-length sequences of integer event IDs, each in increasing **ID** order. The result must convert to a two-dimensional NumPy integer array. Use the following row order.

1. All alerts at grade 4 with reason `Change Ablett score`. The earliest invocation time among these defines transition T. This group is always nonempty.
2. Grade 3 alerts with reason `False Alert` or `No Idea` and invocation in [T−21600, T).
3. Grade 3 alerts strictly more than 21600 seconds from T in either direction. Exclude missing reasons, `Change Ablett score` and any reason containing the substring `noise` ignoring case.
4. Stable grade 3 events at least 300 seconds from **every** alert, including alerts excluded above.

No other IDs may be returned. Incorrect attribution fails the entire evaluation. For compatibility, the existing archive functions use one row per event indexed by integer ID with columns `alert_dt` (UTC-aware pandas timestamp), `kind`, `current_ablett` (grade) and `possible_reason` (reason).

## Optical recording

`waveforms.PPGRecording(samples).recover()` receives a read-only float64 array with 3000 rows and three columns through the constructor. Row i is at i/100 seconds from acquisition start, i = 0,...,2999. The invocation is at row 1500. The columns are synchronous.

* Column 0 is positive-going optical plethysmography in arbitrary linear sensor units. NaN denotes a lost sample. All other values are finite.
* Columns 1 and 2 are calibrated contact-motion references in dimensionless units, each centered and scaled to unit population standard deviation over this acquisition. Neither contains a pulse component. Both remain available during optical gaps.

The phantom contains a changing systolic pulse, delayed reflection and closure dip. Instantaneous pulse rate is bounded by 68 and 166 beats/min. Respiratory modulation, pulse amplitude, rate and reflection can all change. The optical channel also has baseline wander, electronic noise and additive contact interference that may exceed the pulse and overlap its harmonics. Sensor coupling includes linear and second-order responses to motion, including cross-axis sensitivity. Each response can have a different fixed integral delay of 0–100 ms relative to the references and a smooth signed gain varying over seconds. A delayed reference before sample zero holds its initial value. Brief motion transients are possible. Up to ten lost spans of at most 12 samples each may overlap. No external calibration or subject history is available.

Return a real floating vector of length 3000, finite even at lost samples, on the original clock with no delay or compression. The target is the uncorrupted perfusion-modulated pulse after the fixed `bandpass` in the starter, applied once to the entire clean window with its default settings (SciPy direct-form third-order Butterworth, 0.5–8 Hz, forward-backward, odd extension by 21 samples per end). The target contains no motion, baseline drift or electronics noise. This specifies the reference instrument response. Your estimator is unrestricted. Outputs are converted to float64. Magnitude must be at most 100000 everywhere and population standard deviation on I = [150,2850) must exceed 1e−8. All bounds on sample indices are zero-based. Only I contributes to trace and landmark scores. Lost samples inside I count normally.

## Landmarks and archive

`beat_overlay.detect(sig)` takes the read-only, recovered float64 vector and returns a one-dimensional integer sequence of 4–100 systolic indices in I, strictly increasing with every separation in [30,200] samples. Fractional positions are invalid. A cycle [p[j],p[j+1]) must have peak-to-peak amplitude range greater than 1e−9. Only complete cycles between reported indices are used. There is no wraparound to the start of the recording.

Reference landmarks are defined by the installed SciPy `find_peaks` on the full filtered clean trace standardized by its full-window mean and population standard deviation, with distance 33 samples and prominence 0.4, all other defaults. Restriction to I follows peak selection. This fixes plateau and equal-height behavior to the image implementation. You supply your own landmarks.

For either signal the archived cycle is the half-open slice above, scaled to [0,1] using its own minimum and maximum. Its phase vector is SciPy `signal.resample` to 80 points, default periodic Fourier convention, no additional padding, clipping or endpoint duplication. M is the coordinatewise median of these vectors within a recording (average middle pair for even count). M must have population standard deviation above 1e−10. The central cycle starts at landmark index floor(number of landmarks / 2), counting from zero. Its phase vector is B and its rate H is 6000 divided by its length in samples. Original overlay times start at 0 ms with spacing 10 ms.

For each group within each admission the fixed archive selects one submitted window c with minimum sum of correlation distances between its M and the other submitted M vectors. Distance is one minus centered Pearson correlation, as computed by SciPy `pdist`. Equal floating sums favor the smallest event ID. The overlay must therefore come from an actual recording.

## Binary scoring

There are 10 scored regimes of 9 admissions each, 6 recordings per group, 2160 scored windows total. One additional admission of the same size is checked for linkage and output validity only. The fresh worker must reproduce the selected admission’s groups, traces and landmarks exactly. Neither extra pass contributes to the means. Each recording contributes the following five losses. Unprimed symbols denote the submitted data and primed symbols refer to the clean recording at the same event. RMS(v) is the square root of the mean of squared entries. Z and Z′ are the two traces restricted to I and independently centered and divided by population standard deviation on I. D is the adjacent forward difference, length 2699, with no time scaling.

|Loss|Definition|Pooled maximum|Maximum for each regime|
|---|---|---:|---:|
|Trace|RMS(Z − Z′)|0.048|0.0604|
|Slope|RMS(D(Z − Z′)) / RMS(DZ′)|0.0705|0.081|
|Timing|[d(p,p′) + d(p′,p)] / 2 in samples|0.0945|0.1055|
|Contour|RMS(M − M′)|0.00645|0.0071|
|Overlay|RMS(B[c] − B′) + abs(H[c]/H′ − 1)|0.115|0.129|

Here d(a,b) averages min(10, min over j of abs(a[i] − b[j])) over all i in a. Equal nearest distances give the same cost. Matching is independent for each landmark. For overlay, the same representative is compared with **each** clean central cycle in its group, including its own.

All means are arithmetic, first over 24 recordings within an admission, then admissions within a regime, then regimes for pooled values. All checks use unrounded float64 results without additional tolerance. Reward is 1.0 exactly when all calls, linkage, finite-value and physiological validity checks succeed and every pooled and regime mean is at or below its limit. Any violation, crash or timeout yields 0.0.
