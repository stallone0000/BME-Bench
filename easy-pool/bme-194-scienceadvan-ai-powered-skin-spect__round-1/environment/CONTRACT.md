# Paired line-scan palm reconstruction

## Deliverable and execution

Implement the bodies of `DataPath.estimate_gain(self)` in `DataPath.py` and `ParameterImages.recover(self, path, mixed, gain)` in `run_parameter_images.py`. The former returns specimen illumination G and the latter returns both endpoint maps P. Use ordinary floating NumPy arrays. The same path object is available to both calls. Local imports and new workspace helpers are allowed. Each body must contain an implementation beyond a docstring or a single raise. Keep signatures and all other syntax fixed. The grader compares parsed trees with those two bodies removed and checks byte hashes of `process.py`, `hsi.py`, `imaging.py` and `frozen.bin` before and after execution. Keep supplied files otherwise intact.

The offline CPU driver is `python3 -IB /workspace/process.py DIRECTORY`. The workspace is first on its module path. Each sample gets new path and parameter objects. Both sweeps of that sample are available together. Use only that sample's supplied data and the public calibrations. Do not rely on names, order or other samples. Do not change any inputs, intercept the driver, access tests or use the network. Input files are hashed. Work in one process on two CPU threads. The process has 420 seconds for the complete set. Two samples also run in a separate process in reversed order with new names within 90 seconds. Both runs must exit successfully with peak resident memory at most 3 GiB per process. The verifier including scoring has 600 seconds. Every corresponding output entry must agree within absolute tolerance 1e-6 across runs. The public smoke checks only the interface.

## Coordinates and inputs

One sample is an outward and a return sweep of the same deoxygenating phantom. Each plane has H rows and W columns, with H in 32–36 and W in 36–40 for scoring. In all decoded arrays, row y increases down and x increases right. Centers are integers, indexed from zero. The first H rows are the outward plane n=0. Rows H through 2H−1 are the return plane n=1. Both planes use increasing spatial x in storage even though the return is acquired right to left. Bands k increase from 500 to 1000 nm inclusive on 100 uniformly spaced centers. There is no band interpolation.

The driver decodes the two cube files from big-endian int32 dimensions W,2H,100 and C-order big-endian float32 in column, reversed stacked row, band order. The dark file uses big-endian int32 dimensions 2H,100 and C-order big-endian float64 in stacked image order. The following arrays are already decoded. The abbreviated keys are in `path.optics`. Optics entries are float64 except the Boolean mask. Logs are natural.

| Attribute or key | Shape | Meaning |
|---|---|---|
| `path.raw` | 2H,W,100 | float32 integer counts in [0,1023] |
| `path.calibration.dark_image` | 2H,1,100 | additive pedestal in counts |
| `path.calibration.white_image` | 2H,W,100 | positive float32 reference span in counts at unit return and nominal illumination, before persistence |
| `basis` | 100,5 | optical density per coefficient |
| `modes` | 100,5 | log illumination and monitor response modes |
| `witness` | 3,W,100 | positive corrected monitor readings from the same pickoff |
| `ref` | scalar | log monitor noise standard deviation |
| `times` | 2,W | normalized exposure time of each source column |
| `track`, `track_sd` | W, scalar | signed return displacement readings and nominal error standard deviation in pixels |
| `psf`, `back_psf` | W,5,100 each | forward and return line mixing weights, nonnegative and summing to one over taps |
| `retention` | 100 | fraction of detector state retained per exposure, in [0,1) |
| `turn` | scalar | fraction surviving the pause before the return, in [0,1] |
| `sd` | 100 | read noise standard deviation in counts before rounding |
| `mask` | H,W | native circular evaluation region including its boundary |

## Illumination and tissue

G has shape W,100. Both sweeps share the same column-indexed illumination profile. The known differences between sweeps are included in their white spans. True log G at each x lies in the column space of `modes`. The illumination can vary smoothly, jump abruptly and have independent jitter. For each strip s,

```
log witness[s,x,k] = log G[x,k] + b[x] modes[k,4] + noise[s,x,k] + faults[s,x,k].
```

The unknown pickoff bias b is shared by all strips and absent from the specimen arm. It varies smoothly with possible steps and jitter. Noise is independent centered Gaussian of scale `ref`. Gross errors include isolated spikes and transient single-strip blocks. Monitors have no spatial mixing or detector memory. The driver computes `mixed = (raw - dark_image) / (white_image * G[None])` using your G, with faults and persistence still present.

P has shape 2H,W,5. The top and bottom halves are the **native maps at times 0 and 1** in the same coordinates. Channels 0 through 4 are achromatic attenuation, scattering, oxygenated haemoglobin, deoxygenated haemoglobin and water. They are dimensionless phantom loads. Write A and E for the two endpoint maps. The entire rectangle contains tissue. Total haemoglobin Ht = P₂ + P₃ is conserved at each native site. There is no inflow. The transfer D from oxygenated to deoxygenated load is nonnegative, spatially heterogeneous and constant in rate during the acquisition.

```
E = A + D (0,0,-1,1,0)
P(t) = (1-t) A + t E
R(P) = exp(-basis @ P)                         per pixel, componentwise
I[n,y,x,:] = R(P(times[n,x])[y,x,:])
```

Background tissue varies smoothly with mottling. Fine vessels typically raise Ht, predominantly in the deoxygenated component, with a scattering increase around one quarter of the Ht change. Compact patches may raise both water and deoxygenated load while lowering oxygenated load. Oxygen transfer fraction exhibits background gradients and localized peaks. Structures can overlap. The optical calibration has no conversion to absolute clinical concentrations.

## Motion, mixing and detector history

The outward sample U[0] equals I[0]. On return, the displacement d[x] is common to all rows and bands. For U[1,y,x,:], linearly interpolate I[1,:,x,:] at row y+d[x], replicating the closest endpoint outside [0,H−1]. Interpolation acts on reflectance. Motion has a smooth component, jitter and possible abrupt slips. The tracker measures d plus independent centered Gaussian noise of scale `track_sd` and occasional contiguous biased readings. Positive displacement samples a larger native row index.

The detector has calibrated inter-column mixing after line acquisition. For receiving column x, let K be `psf` on the outward sweep and `back_psf` on return. Both use the same spatial sign convention. The instantaneous signal in counts before detector memory is

```
F[n,y,x,k] = white_image[n*H+y,x,k] G[x,k] *
    sum over j=0..4 of K[x,j,k] U[n,y,clip(x+j-2,0,W-1),k].
```

There is no wraparound or ROI padding. Each contributing source already carries its own time and displacement. Each detector row y and band k has a state C, initially zero. Visit n=0 in order x=0 through W−1, multiply C by `turn` once, then visit n=1 in order x=W−1 through 0. At each visit,

```
C = retention[k] C + (1-retention[k]) F[n,y,x,k]
ideal[n*H+y,x,k] = dark_image[n*H+y,0,k] + C
```

Readout adds independent centered Gaussian noise with scale sd[k] and intermittent signed impulses. The ADC rounds to nearest integer, ties to even, and clips to [0,1023]. Contiguous channel defects force 1023. No readout corruption affects C. A value above 1000 triggers the supplied oversaturation flag. No flag excludes a target.

## Hard constraints

Every entry must be finite, G in [0.4,2.5], P in [0,1], Ht in [0.1,1], inclusive without tolerance, even outside the mask. At every site set Δ = E−A. Each of |Δ₀|, |Δ₁|, |Δ₄|, |Δ₂+Δ₃|, Δ₂ and −Δ₃ must be at most 1e-7. This is an absolute tolerance on stationarity, mass balance and direction of transfer. The driver writes exactly W×100 and 2H×W×5 C-order little-endian float64 values respectively, to `gain` and `coeff` in each sample. Any invalid output, exception, timeout, failed integrity or resource check fails the submission.

## Error definitions

Errors are against the hidden noise-free endpoints and specimen illumination. RMS means square root of the arithmetic mean of all indicated squared entries. Differences are estimate minus truth. Use float64 except for the encoder path below. Only native mask pixels enter image errors. Define saturation S = P₂/Ht, V = (S,Ht,P₄) and N = R divided by its band sum at each pixel.

1. **Gain** is RMS log G error over all columns and bands.
2. **Spectrum** is 100 times RMS error in N over both endpoints, pixels and bands.
3. **Oxygen** is RMS error in S over both endpoints and pixels.
4. **Exchange** is RMS error in S(A)−S(E) over pixels.
5. **Detail** is RMS error in V increments over rightward and downward one-pixel edges with both sites in the mask. Each increment is endpoint minus start. Pool both directions, both maps and all three channels before taking RMS. There are no edges between maps.
6. **Response** is the arithmetic mean of two endpoint scores. For each endpoint run the supplied frozen model on truth and estimate R. For each of four feature tensors divide the Euclidean norm of its difference by the larger of the true tensor norm and 1e-8. Average these ratios with weights (64,16,4,1)/85 in encoder order, then add 0.02 times RMS difference of the two raw logits.

For response, `imaging.py` fixes the numerical convention. Convert R to float32, normalize each spectrum to unit L1 norm, crop to the inclusive bounding box of the mask and zero pixels outside the mask before resizing. Use bilinear 224×224 sampling with half-pixel centers (output index i maps to (i+0.5)×input_size/224−0.5), constant endpoint extension and no antialiasing. Use the channels-last batch [truth, estimate] in CPU evaluation mode, without augmentation or further normalization. Convert features and logits to float64 before differences and norms.

## Acceptance

There are six hidden instrument and tissue regimes with twelve independent pairs each. For each metric take the arithmetic mean of the twelve scalar pair errors within each regime. The pooled score is the arithmetic mean of the six regime scores. All six pooled maxima and all six local maxima in every regime must hold simultaneously. Comparisons use unrounded values. Ties pass. The reward is 1.0 only if all requirements pass, otherwise 0.0.

| Error | Pooled maximum | Each regime maximum |
|---|---:|---:|
| Gain | 0.00090 | 0.00100 |
| Spectrum | 0.00367 | 0.00565 |
| Oxygen | 0.01865 | 0.02245 |
| Exchange | 0.02125 | 0.02290 |
| Detail | 0.01755 | 0.02420 |
| Response | 0.01110 | 0.01735 |
