# Cortical gate contract

## What is observed

Each session pairs two recordings from the same simulated implant. The first is an unlabeled calibration day. The second is a playback day with new words, activity patterns and recording conditions. There is no audio, transcript, response time or labeled example. The reference corresponds to audible speech timing. Neural activity can precede a boundary by tens of milliseconds to about 200 ms. A word can contain weak intervals. Across each day speech is the minority.

Two motor cortical grids each supply eight contacts at 1 kHz. Feature columns 0–7 are the first grid, columns 8–15 the second. Contact order within each grid has no spatial significance. A smaller subset on each grid responds consistently to speech, with simultaneous increases in broadband power across grids. Which contacts respond varies between sessions. Non-speech activity can recruit the same contacts on one grid, other contacts on both, or nearly the whole array. Responses can overlap. Background power, gain, interference, contact transients, movement and interruptions can change within a recording. There is no guarantee of a clean initial rest period.

### Fixed acquisition path

The driver operates on deterministic synthetic voltages in microvolts. It uses the supplied `local/features.py` and `local/utils.py`. Within each grid all eight channels contribute to the instantaneous common average. Both causal fourth-order prototype filters run continuously down the time axis, first a 70–170 Hz passband then a 118–122 Hz stopband. Each recording starts with zero filter state. Raw sample k is stamped k ms, starting at zero. Feature i is available at 10(i+1) ms. It uses filtered samples [10(i+1)−50, 10(i+1)), with zeros for negative positions. Each channel reports natural log of mean squared voltage plus 0.01 inside the logarithm. Calibration mean and population standard deviation per column over the entire calibration day standardize both days. No playback statistics enter calibration.

On a telemetry interruption the current ten voltage samples per channel are replaced with zeros before processing. Filters keep running. The inhibit flag applies only to the indicated playback frame. It overrides the output even if speech continues. Neither calibration nor the clean acoustic reference is blanked. Recovery frames can contain filter transients.

## Integration and causality

Work in `/workspace`. Only the portion of `local/clustering.py` **after** the editable section marker is submitted. Keep the marker, prefix and other supplied modules byte-identical. Implement the two methods of `Session` below. Helpers and imports may be added below the marker in that file. Additional files are ignored. Use the supplied Python 3 scientific environment, CPU only, in a single process with at most two compute threads. The evaluator imports your code in an isolated Python process with read-only access to the submitted module. Keep standard input and output free for the driver.

* A new `Session()` receives one `fit(calibration)` call. The supplied fit method calls `_fit_from_original(self, stacked)` once. The argument is float64 with shape (N,32). Row i holds standardized frame i−5 followed by frame i. Negative frame indices are exactly zero in standardized units. You may use all calibration frames together. Return a one-dimensional NumPy ndarray of dtype uint8 and length N with values 0 or 1, aligned to i, and retain session state for playback.
* Next, `step(self, frame, inhibited)` receives one read-only float64 vector of shape (16,) and one Python bool per playback frame. It must return a built-in Python int, 0 or 1. One means open for speech. **Every inhibited frame must return 0.** The next input is released only after the current output. There is no revision, lookahead, flush, latency credit or shift of the output. The new recording starts at i = 0. There is no continuation of the calibration sample history in acquisition.
* Never use another session's data. Make all decisions from these arguments and state derived from them. Seed any randomness. Do not access test files, other processes, clocks, network, hidden data or driver internals. Do not replace supplied methods, modify the harness or replay precomputed masks. Keep total peak memory including the evaluator within 3 GiB. Verification has a 600 s timeout for the entire suite on two CPUs.

## Evaluation

Twelve conditions each contain six independent sessions. Each calibration has 18 trials (N = 7200) and each playback has 32 (12800 frames). The smaller public smoke exercises types only. Trials are contiguous bins [400j,400(j+1)) on each recording, with no filter or decoder reset between them. A trial contains either no speech or one word of roughly 0.7–1.6 s with variable onset. The reference bit for frame i describes the 10 ms interval [10i,10(i+1)) ms. All boundaries are integer multiples of 10 ms and intervals are left inclusive, right exclusive. Every frame counts, including warm-up and inhibited frames.

Each loss is a ratio of sums over the specified population. For the pooled column use all sessions together. Independently repeat the same computation within **each** condition. No averaging of ratios across sessions, no outlier removal and no rounding. Speech and silence both occur in each condition.

* **Calibration edit** and **playback edit** use the respective masks. Within each trial take the minimum number of single-bit insertions, deletions and substitutions converting the predicted sequence to the reference. Each costs 10 ms, a match costs zero. Sum these costs and divide by the number of trials including silent ones. Equal-cost paths give identical scores.
* **Miss** is the number of closed playback frames during speech divided by all playback speech frames. **False alarm** is the number of open playback frames during silence divided by all playback silence frames.
* **Boundary error** uses only playback trials with reference speech. In each, compare the first open index with the first positive reference index and the last open index plus one with the last positive reference index plus one. Use the outermost indices even for disconnected runs. Take absolute differences in frames, multiply by 10 ms and cap each error at 500 ms. If never open, charge 500 ms twice. Sum and divide by twice the number of reference-positive trials.

All limits are inclusive. Reward is 1.0 only if the interface, interlock and every pooled and individual limit hold. Otherwise it is 0.0.

| Loss | Pooled maximum | Maximum in any one condition |
|---|---:|---:|
| Calibration edit (ms/trial) | 129 | 178 |
| Miss (fraction) | 0.0698 | 0.096 |
| False alarm (fraction) | 0.0298 | 0.035 |
| Playback edit (ms/trial) | 159 | 187 |
| Boundary error (ms/edge) | 83 | 95 |
