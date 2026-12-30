# Streaming scalp recorder contract

## Receiver and lifetime

Implement this method on the installed `MultiScalePatchEmbedding` in `/workspace/backbone.py`.

```python
def recover(self, received, indices, side, sigma):
    ...
```

Keep the file byte-identical through the newline ending `    # Receiver extension`. You may edit the receiver below that line and add local Python modules. Keep `instrument.py`, `layout.json` and `frozen.bin` byte-identical. Keep the original class, forward operations, frozen parameters, buffers and evaluation mode intact. Do not mutate inputs, patch libraries, inspect verifier files or other processes, or use precomputed answers, external data, a network or GPU. Use only the current inputs, information from previous calls on this instrument, the installed model and local CPU computation.

The caller constructs a new `Instrument(800)` in evaluation mode for each recording and calls `device.patch_embed.recover` on that same object once per epoch. Ordinary receiver state on this instance is allowed. Each new instrument starts from zero history. No state may pass between instruments. There is one receiver process. A check first runs the same two-epoch input prefix twice on fresh instruments. Corresponding outputs must be numerically identical. Grading then runs four recordings of 12 epochs each, one recording per acquisition regime in the table below. The check has the same integrity requirements and contributes no quality scores.

A call gives exactly one complete four-second epoch. **No lookahead across epochs.** The call must commit the whole result before the next input is released. Earlier outputs cannot be revised. Return only a finite NumPy float32 ndarray of shape [1,19,800] on the original clock and channel grid. The verifier copies and scores each returned trace independently. Keep receiver peak RSS at or below 3072 MiB. Each recovery call has at most 180 seconds. The verifier measures a 560-second total budget including checks and scoring, within a 600-second outer timeout on two CPUs with 4096 MiB container memory. The 560 seconds run from verifier startup after its imports through shutdown of the receiver. The 180 seconds include the call response over the local pipe. Worker startup and each fresh instrument construction must each finish within 30 seconds. Numerical libraries start single-threaded. Results must be deterministic.

## Recording

All indexing starts at zero. `received` is float32 [1,19,800]. Sample t occurs at t/200 seconds from the epoch start on all electrodes. Channel order is Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz. These are single-ended potentials relative to an external reference.

The source is synthetic. It mixes spatially distributed colored backgrounds with diffuse drift, modulated delta, theta, alpha, beta and gamma rhythms, central spindle bursts, focal sharp and slow transients, eye blinks, intermittent muscle activity, electrode steps and colored sensor noise. Their strengths, phases, locations and event times are private. There is no external training set or labeled event channel. Each recording spans three consecutive four-epoch periods with changes in the source mix at epochs 4 and 8. Time within the recording is (800e+t)/200 seconds for epoch e and sample t. The clean signal X in each epoch has only absolute frequencies 0.5 through 75 Hz inclusive in the full length-800 DFT before rounding. Each lead is centered and divided by its own population standard deviation over all 800 samples. The result is rounded to float32 once before acquisition. Physical voltage scale is discarded. There is no zero-sum condition across leads and no waveform continuity guarantee between epochs.

Every finite entry is an exact sample of X. For each lead, exactly 20 entries in each interval [50j,50j+50), j=0…15, are NaN. A burst is a maximal consecutive run of NaNs on that lead within the 800 samples. Count across internal boundaries, including 200-sample boundaries, without wrapping the epoch. Bursts have length 3–8 samples, with lengths 9–10 also allowed if the run crosses a 50-sample boundary. Distinct bursts have at least one observed sample between them. The mask is non-periodic, meaning no lead's 800 flags consist of two or more identical copies of a shorter pattern.

All four acquisition settings use the same mixture of burst geometries. Before multi-lead sharing, each lead and epoch chooses uniformly among five short bursts around four samples each per interval, four around five, three of six or seven, or two interior bursts with 3–4 missing samples at each edge. In the first two cases lengths are respectively a random permutation of (4,4,4,4,4) or (3,4,4,4,5), and (5,5,5,5) or (4,5,5,6), with equiprobable alternatives. The third uses a random permutation of (6,7,7). Leave one observed sample before, between and after these bursts and distribute the remaining observations independently into those gaps with equal probability. In the edge case both edge lengths are independent uniform integers in 3…4. Each interior burst has length 5…8. Choose uniformly from feasible ordered pairs summing to the remaining missing count. Allocate the 30 observations among the three internal gaps by the same rule. Draw lengths and gaps afresh in each interval. In four distinct uniformly sampled intervals choose a random subset of 2…5 leads (uniform size, uniform ordered sample without replacement) and copy the first lead’s mask to the others for that interval, keeping only valid changes. The 20-sample count includes any portions of crossing bursts inside that interval.

For every returned epoch Y the following are hard requirements.

* Preserve every finite received value numerically unchanged.
* Every sample must have absolute value at most 12.
* For each lead separately, `abs(sum_t Y[t]^2 / 800 - 1) <= 0.0000002` in float64. This includes the preserved samples.

## Predictive measurement stream

The transmitter uses the complete X before erasure. The following operations through formation of F are float64, starting with the rounded X. The transmitter never uses the receiver's outputs.

1. Within each lead split X into four aligned blocks of 200 samples. Form U by centered convolution with coefficients [1,4,6,4,1]/16 at offsets −2 through +2. Reflect with endpoint repetition independently in each block. Local indices −2,−1,200,201 map to 1,0,199,198.
2. For each lead and block there are two unreported scalars d (fractional timing skew in samples) and a (contact loading). With U extended by endpoint repetition within the same block, the effective auxiliary waveform at local sample i is
   `V[i] = U[i] + d*(U[i+1]-U[i-1])/2 + a*(U[i+1]+U[i-1]-2*U[i]-0.45*U[i])`.
   This is the complete response model. The voltage stream is unaffected.
3. The auxiliary canceller has a shared active reference. In each aligned 200-sample block take the samplewise mean of V across all 19 leads, including the lead being measured. Apply a 200-point real DFT, retain bins 7…14 inclusive, zero the rest and invert to 200 samples. Call this vector C. Form `R = 0.68*tanh(C/0.8)`. The reference return on each electrode depends on its loading.
4. There are two persistent states. H has shape [1,19,800]. G has one scalar per lead and block position, shape [19,4]. Both start at zero on each new instrument. Within each lead and block form `W = V - (0.90+a)*R - H`, using the corresponding samples of H. The compressor setting is `q = 0.55 + G`. Concatenate the blocks in order and form `F = float32(asinh(q*W)/q)` pointwise, with the inverse hyperbolic sine.
5. After transmission update both states for the next epoch, retaining their block and sample alignment. Neither resets at a contact change or period boundary.
   * `H_next = 0.62*H + 0.19*P(X - mean_channels(X))`. The samplewise mean uses all 19 leads. P retains bins 16…64 inclusive (4…16 Hz) of the length-800 real DFT per lead and zeros all other bins before inversion.
   * `G_next = 0.70*G + 0.30*mean_i(V[i]^2/(1+V[i]^2))` within each lead and 200-sample block. This uses V before cancellation.
   * Store both states in float64. All transforms use unscaled forward DFTs and inverse division by the transform length without padding, taper or time shift.
6. The noiseless feature arrays are exactly `self(torch.from_numpy(F))` on contiguous CPU float32 data in evaluation mode without masks. Learned offsets are included. Scale g=0,1,2 uses p=50,100,200 samples respectively. Patch j covers [jp,(j+1)p). The installed code defines the temporal and spectral branches and feature ordering.

The recording's regime is identified by the three transmitted widths K in scale order. The table gives the ranges of d and a. At epochs 0,4,8 each lead and block takes independent uniform draws of both scalars from the listed ranges. At other epochs draw a fresh pair the same way per lead and block. Independently for each lead with probability 0.18 all four blocks adopt their fresh pairs. Otherwise each pair becomes 0.70 times its previous value plus 0.30 times its fresh draw. No reset flag is sent.

| K | d | a |
|---|---|---|
| 36,40,32 | [−0.135,0.135] | [0,0.120] |
| 40,40,44 | [−0.200,0.200] | [0,0.085] |
| 32,36,40 | [−0.090,0.090] | [0,0.175] |
| 40,32,36 | [−0.165,0.165] | [0,0.145] |

## Transmission

`indices`, `side` and `sigma` are each a tuple of three NumPy arrays ordered by scale. Every epoch and scale independently uses the first K coordinates of a fresh uniform permutation of 0…63. Each packet position draws its standard deviation independently and uniformly from the applicable range below. Coordinate order and these standard deviations are shared across patches and leads within that epoch and scale. These sampling laws are identical across acquisition settings.

* `indices[g]` is int64 [K], with distinct entries in [0,63] in transmission order. `side[g]` is float32 [1,19,800/p,K]. Before the final reordering, word [0,c,j,l] is feature [0,c,j,indices[g][l]] plus errors. No side word is missing.
* Consecutive groups of four words starting at l=0 form packets within each lead, scale and patch. `sigma[g]` is float64 [K] in feature units, constant within a packet. The first 4, 8 and 12 words respectively at the three scales have standard deviations in [0.000005,0.000008]. All others have standard deviations in [0.004,0.007]. Add independent zero-mean Gaussian noise with the indicated standard deviation to each word and round to float32.
* For each lead and aligned 200-sample block independently, exactly two of its eleven higher-precision packets across scales are damaged, selected uniformly without replacement. Other packets are independently damaged with probability drawn uniformly from [0.10,0.20] once per epoch. On each damaged packet add independent zero-mean Gaussian errors of standard deviation 0.22 to all four words and round to float32 again. There are no damage flags.
* Finally, the high-precision circular buffer loses its read position. For each lead and 200-sample block separately, enumerate the eleven higher-precision packets in increasing scale order, then increasing patch order inside the block, then increasing packet order inside the patch. This gives four, four and three packets at the respective scales. Number the resulting slots 0…10. Draw an independent uniform integer s in 0…10. Copy logical packet i to received slot `(i+s) mod 11`, retaining word order within each packet. The shift is unreported. Only the high-precision words of `side` move. The other packets stay in place. The `indices` and `sigma` arrays always describe logical slots before reordering.

The single public smoke call uses a noise-free, undamaged first epoch with zero skew, loading and buffer shift. It checks the interface only.

## Scoring

Use D = Y − X in float64 and M = the NaN locations of the received stream. Each epoch produces five errors. All means weight included scalars equally unless specified. There is no trimming, time alignment or amplitude rescaling.

* **Voltage** is mean absolute D on M only.
* **Bipolar slope** measures the longitudinal chains (0,10,12,14,8), (1,11,13,15,9), (0,2,4,6,8), (1,3,5,7,9) and (16,17,18). For each adjacent pair (u,v) in a chain set `B[t] = D[u,t] - D[v,t]`. Take mean absolute `B[t+1] - B[t]` over all 18 pairs and t=0…798, in standardized units per sample.
* **Rhythm** is mean absolute value over all samples of the 8…30 Hz component of D. Use the transform convention for P with bins 32…120 inclusive.
* **Local peak** is the mean over leads and aligned 50-sample intervals of the largest absolute D in each interval.
* **Representation** uses the full frozen `Instrument(800)` separately on X and Y in CPU float32 evaluation mode on the original grid without the auxiliary response or predictor. The instrument returns three code tensors [1,19,800/p,64] and scale weights [1,3]. For each scale take the float64 mean absolute difference of the codes over all electrodes, patches and coordinates. Multiply by that scale's weight from X and sum over scales. The verifier uses an untouched copy of the instrument.

For each metric separately compute the following six scores in millionths. Multiply means by 1,000,000 before comparison. Use unrounded values.

* **Recording** is the arithmetic mean over all 12 epochs for the indicated K. Check each recording against its own row.
* **Pooled** is the arithmetic mean of the four recording scores.
* **Worst period** is the maximum of twelve means. For each recording take separate four-epoch means over epochs 0–3, 4–7 and 8–11. Each metric has its own maximum across periods and recordings.

| Scope | Voltage | Bipolar slope | Rhythm | Local peak | Representation |
|---|---:|---:|---:|---:|---:|
| 36,40,32 | 138 | 107.5 | 52.5 | 401 | 41.8 |
| 40,40,44 | 139 | 108 | 52.6 | 404 | 42.1 |
| 32,36,40 | 145 | 113 | 54.8 | 422 | 43.3 |
| 40,32,36 | 140 | 109 | 53.2 | 408 | 42.5 |
| Pooled | 137 | 106.5 | 51.9 | 398 | 41.3 |
| Worst period | 156 | 122 | 59.3 | 456 | 46.5 |

Each score must be at or below its ceiling. There is no noise adjustment. Meeting all 30 ceilings and all receiver, integrity and resource requirements earns 1.0. Any failure earns 0.0.
