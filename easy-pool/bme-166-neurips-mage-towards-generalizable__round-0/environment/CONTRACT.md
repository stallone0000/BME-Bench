# Scalp recorder receiver contract

## Entry point

Complete the following method of `MultiScalePatchEmbedding` in `/workspace/backbone.py`.

```python
def recover(self, received, indices, side, sigma):
    ...
```

The caller constructs `Instrument(800)` from `instrument.py` in evaluation mode and calls its `patch_embed.recover`. The object passed as `self` is the actual frozen front end. Its forward operation remains available. Keep every byte through the line `    # Receiver extension` intact. Replace the method below it and add any needed definitions there or in new Python modules in `/workspace`. The instrument loader, layout and parameter bytes must stay unchanged. Do not replace the class, patch library behavior, modify model state, inspect verifier files or other processes, or use anything beyond the supplied inputs, frozen model and local computation. All epochs are independent. No state, training, separate driver, files of answers, network or GPU are needed. Do not mutate inputs.

There are 12 graded calls in one receiver process, one per regime. A call supplies B=3 epochs. The interface check uses B=1. Return a finite NumPy ndarray of dtype float32 with the exact shape and coordinate order of `received`. No additional output is consumed. The entire verifier has 600 s on two CPUs. Keep total memory below 3 GiB. Use repeatable results on CPU. Numerical libraries start with one thread.

## Time, voltage and electrodes

* `received` is float32 [B,19,800]. All indices start at zero. Each epoch covers [0,4) seconds at 200 Hz. Sample t occurs at t/200 seconds simultaneously on all leads. The whole epoch is available offline. No history before t=0 or continuation after t=799 is provided. Do not join epochs.
* Channel order is Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz. These are single-ended potentials relative to a common external reference. There is no zero-sum constraint across electrodes.
* The target X is the complete trace in units of its own per-epoch, per-channel population standard deviation. Physical voltage scale has been discarded. Synthetic lead fields mix transient sources, drifting and amplitude-modulated rhythms, colored background and electrode noise. The full 800-point DFT of each clean lead has support only at absolute frequencies 0.5 through 75 Hz inclusive, before rounding. Normalization uses all 800 samples of each lead, zero mean and unit population variance. X is rounded to float32 once before erasure or feature acquisition. Rounding can leave small residuals.
* Finite entries are exact samples of X. NaN denotes missing voltage. Every nonoverlapping interval [50j,50j+50) has 20 missing samples per lead. Positions vary by lead and time. Bursts may straddle patch boundaries. No finite value flags an erasure.
* Reconstruct X on its original clock. All finite received samples must survive numerically unchanged. Every output magnitude must be at most 12 standard deviations. These are hard recording-integrity limits for the synthetic bench.

## Second stream

The following defines what the instrument measured. It runs before sample loss. The clean trace and untransmitted feature coordinates are unavailable to the receiver.

1. Split X into nonoverlapping 200-sample blocks starting at zero. The auxiliary input F is a centered five-tap convolution within each block. Coefficients in offset order −2 through +2 are [1,4,6,4,1]/16. Reflect with endpoint repetition separately at both ends of every block. Local indices −2,−1,200,201 refer to 1,0,199,198. There is no delay. Accumulate in float64 and store F as float32. This filter applies only to the second stream.
2. The complete noiseless arrays are exactly the outputs of the supplied `self(torch.from_numpy(F))` on contiguous CPU float32 data, without masks, in evaluation mode. They include learned offsets. Each scale g=0,1,2 uses respectively p=50,100,200 samples. Patch j is [jp,(j+1)p), no overlap or end padding. The frozen code defines all internal convolutions, transform normalization, nonlinearities, and feature ordering. There is no extra normalization between the two steps.
3. `indices`, `side`, and `sigma` are each a tuple of three NumPy arrays in this scale order. `indices[g]` is int64 [K], distinct entries in [0,63], shared across the call. K is a multiple of four between 16 and 56 inclusive and can differ by scale. `side[g]` is float32 [B,19,800/p,K]. Entry [b,c,j,l] measures complete feature [b,c,j,indices[g][l]]. Transmission order matters, including within packets. There is no sorting, channel permutation, or time shift.
4. `sigma[g]` is float64 [K] giving additive noise standard deviation in feature units. Entries are positive and constant within each consecutive packet of four words, starting at l=0. The first 4, 8 and 12 words respectively at the three scales are higher precision (standard deviations between 0.000005 and 0.000008). Remaining words have standard deviations between 0.004 and 0.007. Each word has independent zero-mean Gaussian noise with its stated deviation.
5. On damaged packets, all four words also receive independent zero-mean Gaussian errors of standard deviation 0.22. Errors add to the noisy readings, with float32 storage after each addition. There are no damage flags. For each epoch, electrode and aligned one-second block taken separately, exactly two of its eleven higher-precision packets across the three scales are damaged, selected uniformly without replacement. Other packets are independently damaged with probability in [0.10,0.20] fixed within a regime. Packets never cross scales, electrodes or patches. No side word is missing. The smoke example is noise-free and checks only the interface.

## Scoring

Let Y be the submission, D = Y − X in float64, and M the NaN locations of the received stream. Means give each included scalar equal weight unless specified. There is no amplitude adjustment, delay search, trimming, or alignment correction.

| Error | Definition for a regime | Pooled ceiling | Each regime base ceiling |
|---|---|---:|---:|
| Voltage | Mean absolute D on M only | 0.000098 | 0.000130 |
| Slope | Mean of abs(D[t+1] − D[t]) over all epochs, leads and t=0…798, in standardized units per sample | 0.000047 | 0.000061 |
| Rhythm | Mean absolute value of the 8–30 Hz component of D over all samples | 0.000038 | 0.000051 |
| Local peak | Within each aligned 50-sample interval of each lead take the largest absolute D, then average these maxima | 0.000265 | 0.000358 |
| Representation | Clean-weighted absolute encoder error defined below | 0.0000255 | 0.000033 |

For rhythm, use an unwindowed length-800 real DFT along time on each epoch and lead independently. Keep bins 32 through 120 inclusive, zero all other bins, and apply the matching length-800 inverse. The forward transform is unscaled and the inverse includes division by 800. There is no padding or overlap.

For representation, apply the full frozen `Instrument(800)` separately to X and Y, directly on the original grid, in CPU float32 evaluation mode. The instrument returns three code tensors [B,19,800/p,64] and weights [B,3]. For each epoch and scale take the mean absolute difference between the two code tensors over electrodes, patches and coordinates in float64. Multiply each of these three errors by the corresponding weight from X, sum over scales, then take the arithmetic mean over epochs. The verifier uses its own untouched copy of the frozen operations. Neither signal receives the second-stream filter for this metric.

Each regime has a noise factor R = sigma[0][0] / 0.0000063. For each individual test divide the regime error by R and compare to the base ceiling in the last column. This gives recordings with more precise telemetry a correspondingly smaller error budget. The pooled score uses the original errors without this division. The pooled score for each error is the arithmetic mean of its 12 regime values. Every pooled ceiling and every individual ceiling must hold simultaneously. Comparisons use unrounded results and include equality. Tied maxima have the same value and require no index selection. Meeting all limits and the interface and recording-integrity requirements earns 1.0. Any failure earns 0.0.
