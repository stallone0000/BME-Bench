# Streaming scalp recorder contract

## Receiver and lifetime

Implement this method on the installed `MultiScalePatchEmbedding` in `/workspace/backbone.py`.

```python
def recover(self, received, indices, side, sigma):
    ...
```

Keep the file byte-identical through the newline ending `    # Receiver extension`. You may edit the receiver below that line and add local Python modules. Keep `instrument.py`, `layout.json` and `frozen.bin` byte-identical. Keep the original class, forward operations, frozen parameters, buffers and evaluation mode intact. Do not mutate inputs, patch libraries, inspect verifier files or other processes, or use precomputed answers, external data, a network or GPU. Use only the current inputs, information from previous calls on this instrument, the installed model and local CPU computation.

The caller constructs a new `Instrument(800)` in evaluation mode for each recording and calls `device.patch_embed.recover` on that same object once per epoch. Ordinary receiver state on this instance is allowed. Each new instrument starts from zero history. No state may pass between instruments. There is one receiver process. A check first runs the same two-epoch input prefix twice on fresh instruments. Corresponding outputs must be numerically identical. Grading then runs four recordings of 12 epochs each, one recording per acquisition regime in the table below. The check has the same integrity requirements and contributes no quality scores.

A call gives exactly one complete four-second epoch. **No lookahead across epochs.** The call must commit the whole result before the next input is released. Earlier outputs cannot be revised. Return only a finite NumPy float32 ndarray of shape [1,19,800] on the original clock and channel grid. The verifier copies and scores each returned trace independently. Keep receiver peak RSS at or below 3072 MiB. Each recovery call has at most 180 seconds. The verifier measures a 560-second total budget including checks and scoring, within a 600-second outer timeout on two CPUs with 4096 MiB container memory. Numerical libraries start single-threaded. Results must be deterministic.

## Recording

All indexing starts at zero. `received` is float32 [1,19,800]. Sample t occurs at t/200 seconds from the epoch start on all electrodes. Channel order is Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz. These are single-ended potentials relative to an external reference.

The synthetic source includes spatial mixtures of transients, modulated rhythms, colored background, electrode noise and artifacts. Each recording spans three consecutive four-epoch periods with changes in the source mix at epochs 4 and 8. Time within the recording is (800e+t)/200 seconds for epoch e and sample t. The clean signal X in each epoch has only absolute frequencies 0.5 through 75 Hz inclusive in the full length-800 DFT before rounding. Each lead is centered and divided by its own population standard deviation over all 800 samples. The result is rounded to float32 once before acquisition. Physical voltage scale is discarded. There is no zero-sum condition across leads and no waveform continuity guarantee between epochs.

Every finite entry is an exact sample of X. For each lead, exactly 20 entries in each interval [50j,50j+50), j=0…15, are NaN. A burst is a maximal consecutive run of NaNs on that lead within the 800 samples. Count across internal boundaries, including 200-sample boundaries, without wrapping the epoch. Bursts have length 3–8 samples, with lengths 9–10 also allowed if the run crosses a 50-sample boundary. Distinct bursts have at least one observed sample between them. The mask is non-periodic, meaning no lead's 800 flags consist of two or more identical copies of a shorter pattern.

All four acquisition settings use the same mixture of burst geometries. Before multi-lead sharing, each lead and epoch chooses uniformly among five short bursts around four samples each per interval, four around five, three of six or seven, or two interior bursts with 3–4 missing samples at each edge. Positions vary across intervals. Some intervals are shared across leads, subject to the same final run limits. The 20-sample count includes any portions of crossing bursts inside that interval.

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
3. Let H be a [1,19,800] predictor, initially zero for each new instrument. Concatenate the V blocks in their original positions. The encoder input is `F = float32(V - H)`. After transmission update the predictor for the next epoch by
   `H_next = 0.62*H + 0.19*P(X - mean_channels(X))`.
   The mean at each sample uses all 19 leads. Keep H in float64 and align its sample t with sample t of the next epoch. P takes the unscaled real DFT along the 800-point time axis independently per lead, keeps bins 16…64 inclusive (4…16 Hz), zeros all others and uses the matching inverse with division by 800. No taper, padding or time shift applies. The predictor persists through contact changes.
4. The noiseless feature arrays are exactly `self(torch.from_numpy(F))` on contiguous CPU float32 data in evaluation mode without masks. Learned offsets are included. Scale g=0,1,2 uses p=50,100,200 samples respectively. Patch j covers [jp,(j+1)p). The installed code defines the temporal and spectral branches and feature ordering.

The recording's regime is identified by the three transmitted widths K in scale order. The table gives the ranges of d and a. At epochs 0,4,8 each lead and block takes independent uniform draws of both scalars from the listed ranges. At other epochs draw a fresh pair the same way per lead and block. Independently for each lead with probability 0.18 all four blocks adopt their fresh pairs. Otherwise each pair becomes 0.70 times its previous value plus 0.30 times its fresh draw. No reset flag is sent.

| K | d | a |
|---|---|---|
| 36,40,32 | [−0.135,0.135] | [0,0.120] |
| 40,40,44 | [−0.200,0.200] | [0,0.085] |
| 32,36,40 | [−0.090,0.090] | [0,0.175] |
| 40,32,36 | [−0.165,0.165] | [0,0.145] |

## Transmission

`indices`, `side` and `sigma` are each a tuple of three NumPy arrays ordered by scale. Every epoch and scale independently uses the first K coordinates of a fresh uniform permutation of 0…63. Each packet position draws its standard deviation independently and uniformly from the applicable range below. Coordinate order and these standard deviations are shared across patches and leads within that epoch and scale. These sampling laws are identical across acquisition settings.

* `indices[g]` is int64 [K], with distinct entries in [0,63] in transmission order. `side[g]` is float32 [1,19,800/p,K]. Word [0,c,j,l] is feature [0,c,j,indices[g][l]] plus errors. No side word is missing.
* Consecutive groups of four words starting at l=0 form packets within each lead, scale and patch. `sigma[g]` is float64 [K] in feature units, constant within a packet. The first 4, 8 and 12 words respectively at the three scales have standard deviations in [0.000005,0.000008]. All others have standard deviations in [0.004,0.007]. Add independent zero-mean Gaussian noise with the indicated standard deviation to each word and round to float32.
* For each lead and aligned 200-sample block independently, exactly two of its eleven higher-precision packets across scales are damaged, selected uniformly without replacement. Other packets are independently damaged with probability drawn uniformly from [0.10,0.20] once per epoch. On each damaged packet add independent zero-mean Gaussian errors of standard deviation 0.22 to all four words and round to float32 again. There are no damage flags.

The single public smoke call uses a noise-free, undamaged first epoch with zero skew and loading. It checks the interface only.

## Scoring

Use D = Y − X in float64 and M = the NaN locations of the received stream. Each epoch produces five errors. All means weight included scalars equally unless specified. There is no trimming, time alignment or amplitude rescaling.

* **Voltage** is mean absolute D on M only.
* **Slope** is mean absolute `D[t+1] - D[t]` over leads and t=0…798, in standardized units per sample.
* **Rhythm** is mean absolute value over all samples of the 8…30 Hz component of D. Use the transform convention for P with bins 32…120 inclusive.
* **Local peak** is the mean over leads and aligned 50-sample intervals of the largest absolute D in each interval.
* **Representation** uses the full frozen `Instrument(800)` separately on X and Y in CPU float32 evaluation mode on the original grid without the auxiliary response or predictor. The instrument returns three code tensors [1,19,800/p,64] and scale weights [1,3]. For each scale take the float64 mean absolute difference of the codes over all electrodes, patches and coordinates. Multiply by that scale's weight from X and sum over scales. The verifier uses an untouched copy of the instrument.

For each metric separately take the arithmetic mean over the 12 epochs of each recording. The **worst recording** is the maximum of those four means. The **pooled** error is their arithmetic mean. The table lists ceilings in **millionths** of the defined units. Divide each entry by 1,000,000 before comparing. All four width settings have the same recording ceilings. There is no noise adjustment.

| Scope | Voltage | Slope | Rhythm | Local peak | Representation |
|---|---:|---:|---:|---:|---:|
| Worst recording | 141 | 62.5 | 53.5 | 405 | 41 |
| Pooled | 132 | 58.5 | 50.5 | 380 | 38.6 |

Each of the 12 four-epoch periods also has a ceiling for each metric. Within each recording average the epoch errors separately over epochs 0–3, 4–7 and 8–11 inclusive. Divide each period mean in millionths by the corresponding worst-recording ceiling in the table. For each metric the maximum of these 12 ratios must be at most **1.13**. Ties give the same maximum.

The verifier checks all four recording means against each worst-recording ceiling, which is equivalent to checking their maximum. All comparisons use unrounded values. Meeting every ceiling and all receiver, integrity and resource requirements earns 1.0. Any failure earns 0.0.
