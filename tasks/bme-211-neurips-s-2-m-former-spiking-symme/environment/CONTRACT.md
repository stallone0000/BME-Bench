# Receiver contract

## Execution

The unit of work is one independent recording. Implement these instance methods in the supplied class in `circuit.py` below the line `    # Editable receiver starts here`. Retain the marker. You may add Python helpers below it or in separate modules under `/workspace`. Leave everything above it and all of `receive.py` byte-for-byte intact. No separate executable is invoked.

* `restore(record)` returns `(mean, healthy, state)`. The first two are NumPy float64 arrays of shapes (N,8) and (N,64). The third is any local object you need for this record.
* `propagate(record, mean, state)` returns a NumPy float64 array of shape (8,N,8). The first dimension indexes equally weighted, complete hypothetical cortical histories. Their order has no significance. At every sample and source their arithmetic mean must agree with `mean` to absolute error at most 1e-8.
* Keep all cortical traces finite and within [-32,32] microvolts, including the guards. Every entry of `healthy` must be a finite probability in [0,1]. Supply values even at lost samples. Preserve all record keys, shapes, dtypes and values including the NaN mask across both calls. Preserve both returned estimates through propagation. The driver serializes these arrays with NumPy, without pickle. The serialized nine histories together and the contact array separately each have a 4096-byte allowance beyond raw data size.

Each call pair gets a fresh block. You may use all times within that recording, including future samples. Use only the supplied recording and local code and libraries. Do not inspect other recordings, file names, verifier files or answers, modify the instrument at runtime, or use external resources. Use deterministic computation and fixed seeds for any randomness. Work in-process on two CPU threads within 1.5 GiB. The scored receiver process has 480 s for the entire scored batch with peak RSS at most 1536 MiB on Linux. A separate process with the same RSS limit has 90 s for three short interface probes (128, 256 and 256 samples, with independent loss probabilities 0, 0.15 and 0.08 respectively) and a repeat of the last probe on a fresh block. Repeated means, probabilities and paths must agree elementwise within 1e-10 absolute error, allowing a permutation of whole paths. The container has two CPUs, 4096 MiB RAM and no GPU. The overall verification timeout including instrument evaluation is 600 s. These are timeouts, with no timing component in the score. The smoke fixture is only for import and interface checks.

## Calibrated acquisition model

All indices are zero based. Intervals exclude the right endpoint. `record` is a dictionary of float64 arrays. N is divisible by 128, between 128 and 4096. The 60 scored recordings have N = 1536. No channel permutation, normalization or rereferencing is implicit. There are two clocks, both nominally 128 Hz, starting at time zero.

**Source clock.** The latent X has shape (N,10), in microvolts. Columns 0 through 7 are the desired cortical coordinates, including paired lateral rhythms, slower speech tracking and faster activity. Columns 8 and 9 represent ocular and line interference. The required `mean` and histories have exactly the original time order, signs, scales and first eight column indices of X. Time t is t/128 seconds.

* `ar` (10,2) and `sd` (N,10) describe the source population. Each X[t,d] is the sum of ar[d,0] times X[t-1,d], ar[d,1] times X[t-2,d] and an independent zero-mean Gaussian innovation of standard deviation sd[t,d] in microvolts. Samples before zero are zero. No circular history or warm start. Coefficients are stable and the innovation scales are positive. Lateral attention and blink intensity can change within a record.
* `montage` (8,8) is a dimensionless spatial projection for the spectral measurements only. Its rows are virtual scalp sites in the order used by the instrument.

**Observation clock.** `y` (N,64) contains electrode voltages in microvolts, with NaN for unavailable samples. For electrode c the bank is floor(c/16). A packet comprises rows 32j through 32j+31. Bank 0 always has offset zero. In every packet each other bank independently has an unknown offset uniformly distributed over the five integers from -2 to 2. The source index sampled at observation row t is **t plus that bank's offset for that packet**. The first two and last two rows are entirely absent. No wraparound, interpolation or out-of-domain values are observed. Packet boundaries may duplicate or skip source samples. There are two additional loss mechanisms, both independent of signals, latent states, offsets and each other.

* Each electrode sample drops independently with a recording-specific probability in [0,0.15].
* In scored recordings, each bank sends four telemetry fragments per 16-row interval starting at multiples of 16. Each fragment contains all 16 rows for four consecutive electrodes, grouped by floor(c/4). Independently for each bank and interval, with probability 0.60 (0.80 for Intermittent link), one uniformly chosen fragment is erased. A sample lost by either mechanism is absent. Short probes have only the independent losses and guards. No clock or state pauses during an erasure.

* `contact` (9,) supplies a refresh probability h followed by a probability vector pi of length eight. Each electrode independently starts with a state drawn from pi at observation row zero. At each subsequent row it retains its state with probability 1-h and otherwise draws afresh from pi, including the possibility of the same state. This clock advances once per observation row even during losses and across packet boundaries. The state is independent of source and offset processes. `healthy[t,c]` estimates the probability of state 0 at that observation row and electrode.
* `lead` (8,64,10) gives the dimensionless spatial response of every electrode in each state. State 0 is intact, 1 is attenuated contact, and 2 through 7 describe different strengths and directions of bridging. For state s the noise-free electrode input V[t,c] is the dot product of lead[s,c,:] with the full ten-coordinate source at the sampled source index. The calibration already includes the entire bridge response. There is no recursive mixing between measured channels.
* `sigma` (8,) gives positive noise standard deviations in microvolts. The input-referred errors e[t,c] are independent zero-mean Gaussian draws with standard deviation sigma[s], conditional on the contact states. Duplicated source samples have independent errors.

**Unlogged analog front end.** Motion appears as a residual common-mode voltage. Two switchable reference paths have different imbalance patterns. A change in electrode impedance alters the conversion of this voltage to the measured differential signal. The following synthetic calibration is linear in the source and pickup voltages for fixed hardware states. For observation row t, channel c, bank b, packet j, contact state s and reference path r = path[j,b], the available voltage is

    y[t,c] = g[j,b] * (V[t,c] + e[t,c]) + (u[r,c] + beta[c] * d[s]) * R[t,b]
    d = (0, 0.48, -0.22, -0.26, -0.31, -0.24, -0.29, -0.35).

The eight dimensionless contrasts d are fixed. The gain, reference path, both imbalance patterns, sensitivity and motion voltage are hidden. The contact state here is exactly the state that selects the lead and noise scale. Pickup enters after amplification. The remaining random draws below are mutually independent and independent of the neural, contact, timing and loss processes conditional on the population parameters, except for the dependencies specified below. All front-end dynamics use the observation clock. There is no quiet calibration interval.

* Each bank in each packet selects a gain range independently from {0.62, 1, 1.46}. The three selection probabilities are constant within a recording, each between 0.15 and 0.55 inclusive. Multiply each selection by an independent uniform factor on [0.98,1.02]. The timing master is subject to the same gain changes.
* Independently per bank, path[0,b] is uniform on {0,1}. At each subsequent packet boundary, flip the bank's path with a constant probability in [0.18,0.70] common to the recording. Decisions are independent across boundaries. Switching changes the coupling immediately. It does not reset R, the contacts or the sources.
* For each path independently draw a uniform deviation in [-0.55,0.55] per electrode, independently across electrodes. Subtract the mean of the 16 deviations within each bank and add one to obtain u[r,c]. Independently draw beta[c] uniformly in [0.6,1.2] per electrode. Both patterns and all beta values are dimensionless and fixed for a recording. Use the signed coefficient as written, without clipping or further normalization.
* Each bank has its own unit-variance Gaussian process Z. Start Z[0] as standard normal, then Z[t] = rho Z[t-1] + sqrt(1-rho²) z[t] with fresh independent standard normal z. The common recording parameter rho lies in [0.1,0.95]. R is Z multiplied by a microvolt scale held for each successive 128 observation rows starting at zero. Each such scale per bank is a fresh uniform draw on [3,5], multiplied by 1.65 with a recording-specific probability in [0.35,0.75], otherwise unchanged. Z continues across scale changes.

The population parameters within these ranges, including the gain probabilities and pickup statistics, are withheld. Gain changes affect the noise floor, reference pickup is added after amplification and neither constitutes a contact fault. The monitoring target remains the actual electrode state on the observation clock.

## Instrument and losses

There are six acquisition regimes with ten independent recordings apiece. The following are six scalar losses for **each** recording. All means are unweighted over every indexed element in the specified set. The clean contact labels and X are withheld. No thresholding of probabilities, selection of a best path, sign matching, rescaling or alignment is performed.

Use the **same** reported contact probabilities for both monitoring losses. Include every observation row, even missing samples and guards.

* W is the mean of (1-healthy)² over all intact electrode samples. D is the mean of healthy² over all faulty samples (state other than zero).
* At a given electrode, an onset is a transition from state zero at t-1 to a faulty state at t, for t >= 1. Take the first six rows of that fault episode, starting at t and stopping before the next intact row or end of recording if sooner. Switching between faulty states continues the episode. A fault already present at row zero has no observed onset. A is the mean of healthy² over the union of these onset intervals, weighting each included electrode sample equally. All three sets are nonempty in scored recordings. This is retrospective onset localization with the same full-record access as the other losses.

1. Warning-sensitive loss F = 0.85 W + 0.15 D.
2. Onset-sensitive miss loss M = 0.5 D + 0.5 A.
3. Cortical loss C is mean absolute error of `mean` against X[:,0:8], in microvolts. For C and all following losses remove exactly 64 samples at each end, retaining [64,N-64).
4. Spectral loss E is mean absolute error at the entropy tap, in nats.
5. Event loss S is mean squared error at the binary spatial event tap, i.e. a Brier score.
6. Fusion loss U is mean squared error at the pooled dual output in squared instrument units.

For E, S and U, the target is the tap on the true cortical history. The prediction is the arithmetic mean of that tap over the eight histories. Take the absolute difference for E or the squared difference for S and U **after** this averaging, then average over all windows, steps where present, channels and positions. The frozen `DualBlock.observe` defines the taps exactly. The evaluator passes the cropped truth followed by the eight cropped histories together, with the supplied montage, as CPU float32 tensors. Tap values are converted to float64 before averaging and scoring. Source and contact errors use float64 throughout.

Windows begin at original indices 64, 128, ... in steps of 64 and contain 128 consecutive samples. Only complete windows are used. Each window is independent. The spectral tap has eight sites and five bands of integer Hz bins [1,4), [4,8), [8,13), [13,30), [30,46), with rectangular windows, no detrending or extra FFT padding. The four internal steps use repeated currents with zero initial membrane at each site for each window. Equality at threshold fires and resets. Convolution padding is zero. Max pooling has implicit negative infinity padding with the first maximal value on ties. The spatial tap has shape (4,8,128) per window and the fused tap (4,8,104). The final spectral token is repeated once before grouping the joined output into consecutive triples. Window order within each path is chronological. No decisions or ties in an internal estimator are graded separately.

## Acceptance

For each loss, average the ten recordings within a regime. Compare that regime mean against its own ceiling. Also average all six regime means and compare against the pooled ceiling. The regime describes the acquisition population. Its label and parameters beyond the supplied calibrations are withheld. No classification or regime identifier is required.

| Maximum permitted value | F | M | C | E | S | U |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled | 0.0339 | 0.0775 | 0.1231 | 0.0292 | 0.0441 | 0.0775 |
| Slow reference motion | 0.041 | 0.0836 | 0.1306 | 0.0321 | 0.0459 | 0.084 |
| Low gain | 0.0302 | 0.0703 | 0.1202 | 0.0279 | 0.0438 | 0.0749 |
| Asymmetric bridges | 0.0317 | 0.0769 | 0.12 | 0.0276 | 0.0435 | 0.0727 |
| Blink and mains surge | 0.033 | 0.0736 | 0.1211 | 0.0284 | 0.044 | 0.0742 |
| Intermittent link | 0.0401 | 0.0983 | 0.1381 | 0.0329 | 0.0479 | 0.0891 |
| Broadband pickup | 0.0297 | 0.0701 | 0.1195 | 0.0275 | 0.0432 | 0.0726 |

All 42 comparisons use unrounded values with inclusive upper bounds and no extra tolerance. A violation of any bound, frozen code restriction, interface or resource check, an exception or a timeout gives zero. Passing everything gives one.
