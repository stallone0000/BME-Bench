# Closed-loop visual spelling on a virtual clock

## Integration

Work in /workspace. Keep flashes.csv and all bytes preceding the line
`# Editable methods below` in speller.py unchanged, including line endings.
Keep that boundary line. Implement Speller.calibrate, Speller.begin and
Speller.observe there. You may add helpers and imports below the boundary
or use additional local modules. Python 3 runs a single interpreter with
/workspace on the import path. Leave stdout to the event transport.
Do not modify display or inlet state, replace the host methods, or change
the input arrays. Treat them as read-only. Use your own attributes for state.

Use only supplied calibration data, current and earlier observations in
the same session, the public workspace and installed libraries. No network,
external data, file or process inspection of the evaluator, hidden seed
reconstruction, or cross-session learning. Use deterministic CPU computation.
The entire suite must finish within 600 seconds on two CPUs. Keep total
working memory within 3 GiB. There is no speed ranking by host runtime.

## Session and clocks

The display creates one Speller per session. Its 7 by 9 layout is indexed
0 through 62 in row-major order. Index 62 is backspace and removes the last
character if present. All other keys append their symbol. The text starts
empty. A hidden target is a key index, including for backspace on empty text.
The display permutes the 63 rows of flashes.csv once per session. The file
has 126 binary frames per row. Frame zero starts each trial. Nominal
presentation cycles through the row twice without a gap. Some actual
frames may repeat a previous nominal frame across all keys, with the
nominal clock continuing. The supplied flash arrays already incorporate
the layout and measured frame states. Always report probabilities by
**key index**, never by file row. 0 is dark, 1 bright.

Each trial starts a new time axis. Frame j occupies [j/60,(j+1)/60)
seconds. EEG row i is at i/120 seconds, so rows 2j and 2j+1 fall in
frame j. No clock offset is added to these timestamps. Physiological
response lag is part of the signal. This interface starts at the 120 Hz
analysis grid. No raw amplifier data or further resampling is required.
Each EEG row gives microvolts in channel order Fz, T7, T8, POz, O1, Oz,
O2, Iz. There is no pre-trial evoked activity and no wraparound of the
response. Pre-trial drive is absent, distinct from a presented dark frame.
No padding, feedback or post-trial samples are supplied or scored.

* `calibrate(flashes, eeg, cues)` runs once with ten independent cued
  trials. The shapes are (10,63,252), (10,504,8), (10,). Entry cues[t]
  is the attended key throughout trial t. Flash arrays are uint8,
  EEG arrays finite float64, cues int64. There is no clean waveform label.
* `begin()` starts each online trial. Both initialization methods return
  values that are ignored. Calibration and earlier session state may persist.
* `observe(flashes, eeg)` runs once per new block. Shapes are (63,6)
  and (12,8), with the same dtypes. Update k, numbered from 1, ends at
  k/10 s and delivers only frames [6(k−1),6k) and samples [12(k−1),12k).
  No overlapping or missing indices. After a selection, the host polls
  the inlet, applies that key exactly once and ends the trial. It reserves
  0.7 s for feedback and 0.3 s for rest outside the scored exposure time.
  No correctness feedback is provided. Online targets are independent
  uniform keys, with replacement. There is no language prior.

## Observations and estimands

The hidden data are forward simulations of superposed electrical sources.
The attended component W is the noiseless eight-channel contribution
of the target alone, in the given reference and microvolts. It includes
the trial's actual gain, lag and scalp distribution. Within a trial the
response is repeatable, with sensitivity to both frame brightness and
changes of state. Responses overlap across several frames, with dominant
deflections roughly 60–180 ms after stimulation and tails within 260 ms.
Some trials have strongly attenuated responses. Online latency can move by tens of milliseconds relative to calibration.
Response strength, spatial mixing and latency can drift independently.
There may be a weaker co-stimulated source from another key, background
rhythms, colored and common-mode noise, blinks and intermittent electrode
artifacts. These are excluded from W. Display disruptions affect W through
the measured flashes. No artifact mask is given. The typical clean
per-channel RMS is a fraction of a microvolt, below the background.
The forward model and session parameters are unknown to the decoder.

## Output and hard validity rules

Return four values `(p, marker, response, strength)` per update.
All numerical outputs except marker must be real and finite when converted
to float64. p has shape (63,), each element in [0,1], and absolute sum
error at most 1e-6. Probabilities are used as submitted. marker must be
a Python int. A wait is exactly -1 and requires both remaining values
to be None. Wait on updates 1–4. Select once on an update 5–42 inclusive.
A selection must be the smallest index attaining the largest submitted
probability. Update 42 requires selection even in a tie. No abstentions.

At selection K, response is the estimate of W for **all** samples
[0,12K), shape (12K,8). Earlier estimates may use all information up to
K. strength is an independent positive scalar estimate of the RMS of W
over all 96K entries. It may differ from the RMS of response. No lag
realignment, gain fitting, centering, cropping or masking is performed
during scoring.

## Binary reward

Every trial contributes the following six losses. y is its intended key.
Let p_k denote the probability vector at update k, held fixed at p_K
for k greater than K. All logs are natural.

1. Exposure in seconds is K/10.
2. Early probability loss is the mean over k = 5 through 18 inclusive
   of the sum over 63 keys i of (p_k[i] − 1{i=y})².
3. Selection log loss is −log(max(0.000001, p_K[y])).
4. Waveform error is ||response − W||_F / ||W||_F on the selected prefix.
5. Strength error is |log(strength / sqrt(mean(W²)))| on that prefix.
   Clean signal energy is always positive.
6. Wrong selection is 1 if marker differs from y and 0 otherwise.

The verifier uses 12 hidden regimes, each with 8 sessions of 24 online
trials. It takes the arithmetic mean per trial within each regime, then
the arithmetic mean of the 12 regime means. Reward is 1 exactly when
all validity checks pass and all six pooled means and every regime mean
are at or below the corresponding ceilings. Comparisons use unrounded
float64 values with no added tolerance. Otherwise reward is 0.

| Loss | Pooled ceiling | Each regime ceiling |
| --- | ---: | ---: |
| Exposure | 3.18 | 3.65 |
| Early probability | 0.84 | 0.96 |
| Selection log | 0.804 | 1.02 |
| Waveform | 0.875 | 1.0 |
| Strength | 0.272 | 0.33 |
| Wrong selection | 0.173 | 0.235 |
