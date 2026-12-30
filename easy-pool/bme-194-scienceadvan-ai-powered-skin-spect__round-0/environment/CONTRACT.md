# Line-scan palm reconstruction

## Deliverable

Implement the bodies of `DataPath.estimate_gain(self)` in `DataPath.py` and `ParameterImages.recover(self, path, mixed, gain)` in `run_parameter_images.py`. Keep all other syntax in those files fixed, including signatures. Local imports inside the bodies and new helper modules in the workspace are allowed. The grader compares the parsed trees with the two bodies removed. It checks byte hashes of `process.py`, `hsi.py`, `imaging.py` and `frozen.bin`. Leave the rest of the supplied code intact. No alternate entry point is used.

A single `python3 -IB /workspace/process.py DIRECTORY` process runs all samples. The workspace is first on its module path. Each sample gets a new path and parameter object. Process each independently from its supplied arrays. Do not rely on filenames, order or other samples. Do not modify inputs, intercept the driver, read test files or access the network. Work deterministically on two CPU threads with at most 3 GiB total memory. The entire verifier, including scoring, has 600 seconds. The tiny smoke fixture checks format only.

## Sensor coordinates and data

A scan is one complete exposure sequence. All columns and reference readings for this scan are available together. There is no temporal history, forecast or cross-scan alignment. All arrays below use zero-based indices. In the decoded field, row y increases down, column x increases right in scan order. Centers are integer binned pixels. Bands k increase from 500 to 1000 nm inclusive on 100 equally spaced centers. There are no samples between bands. H and W are the row and column counts inferred from `path.raw`. Graded images have 40–64 rows and columns. The circular Boolean mask is supplied at native resolution and includes its boundary. Tissue extends through the full rectangular sensor field, even outside the annotation.

The loader supplies the following arrays. Read the decoded arrays directly. The two cube files have three big-endian int32 dimensions W,H,100 followed by C-order big-endian float32 in scan-column, reversed-row, band order. The dark file uses two big-endian int32 dimensions H,100 followed by C-order big-endian float64, with rows already in image order.

| Attribute | Shape | Meaning |
|---|---|---|
| `path.raw` | H,W,100 | integer counts stored as float32, 0 through 1023 |
| `path.calibration.dark_image` | H,1,100 | additive dark pedestal in counts, broadcast over columns |
| `path.calibration.white_image` | H,W,100 | positive dark-subtracted reference span in counts at unit return and nominal lamp power |
| `path.optics["basis"]` | 100,5 | dimensionless optical density per unit coefficient |
| `modes` | 100,5 | dimensionless lamp response modes |
| `witness` | 3,W,100 | positive relative readings from three monitor strips, simultaneous with the corresponding scan column, already dark and white corrected |
| `ref` | scalar | nominal standard deviation of log monitor noise |
| `psf` | W,5,100 | nonnegative spatial mixing weights summing to one over the middle index |
| `sd` | 100 | detector noise standard deviation in counts before rounding |
| `mask` | H,W | annotated evaluation region |

The abbreviated keys in the table are also in `path.optics`. All optical arrays except the mask are float64. The supplied monitor and basis calibrations apply to every row. Logs are natural.

## Physical meaning of the outputs

Return ordinary floating NumPy arrays. The first method returns G of shape W,100. For a fixed column the true log gain lies in the column space of `modes`. Each log witness reading equals the matching log gain plus independent centered Gaussian noise of scale `ref`, with occasional additional gross errors. Lamp variation can have smooth, abrupt and small uncorrelated components across columns. The monitor is not subject to the tissue spatial response.

The driver provides the second method with the same path, your G and the H,W,100 array `mixed` equal to (raw − dark)/(white × G), including faulty values. Return P of shape H,W,5 in this order.

| Index | Coefficient |
|---|---|
| 0 | achromatic attenuation |
| 1 | scattering load |
| 2 | oxygenated haemoglobin load |
| 3 | deoxygenated haemoglobin load |
| 4 | water load |

All quantities are dimensionless phantom parameters. At each native pixel the optical density vector is `basis @ P[y,x]`. Its ideal diffuse reflectance R is the componentwise exponential of the negative density. The ideal detector count for (y,x,k) is

```
dark[y,0,k] + white[y,x,k] * G[x,k] *
    sum over j = 0..4 of psf[x,j,k] * R[y,clip(x+j-2,0,W-1),k].
```

The weights belong to the receiving column. Replicate the nearest sensor endpoint beyond either edge. There is no vertical mixing, wraparound, ROI padding in the sensor model or band resampling. Counts include independent zero-mean Gaussian noise of scale `sd[k]`, intermittent large impulses and contiguous saturated channel defects. The ADC rounds to nearest integer (half to even) and clips to [0,1023]. Defective blocks read 1023. A value above 1000 triggers the instrument's oversaturation flag. No flag removes any target pixel from evaluation.

The phantoms combine smoothly varying background tissue, mottling, fine vessel ridges and compact oxygen-poor patches. The attenuation and scattering fields vary independently at large scales. Vessel ridges typically raise total haemoglobin with a larger deoxygenated contribution, a smaller scattering increase (about one quarter of the total load change) and little water change. Compact patches can increase both water and deoxygenated load while reducing oxygenated load. These patterns overlap in arbitrary orientations. The effective basis is a bench calibration, with no conversion to absolute clinical concentrations.

All returned entries must be finite. Every gain must be in [0.4,2.5], every coefficient in [0,1], and total haemoglobin in [0.1,1], including outside the mask. Bounds are inclusive with no tolerance. The driver writes C-order little-endian float64 results. Interface exceptions, changed protected code, missing outputs, timeout or any invalid result fail the whole submission.

## Error definitions

The grader computes the following for each scan against its hidden noise-free G and P. RMS means the square root of the arithmetic mean of entrywise squares over the indicated elements. Differences are estimate minus truth. All native image metrics use only mask pixels. In each image define Ht = P₂ + P₃, S = P₂/Ht and V = (S,Ht,P₄). Use N = R divided by the sum over its 100 bands at each pixel.

1. **Gain** is RMS of the log gain difference over all columns and bands.
2. **Spectrum** is 100 times RMS of the N difference over pixels and bands.
3. **Oxygen** is RMS of the S difference over pixels.
4. **Loads** is RMS of the (Ht,P₄) difference over pixels and both channels.
5. **Detail** is RMS of the difference in V increments over all rightward and downward one-pixel edges with both endpoints in the mask and all three channels. Each edge contributes once, with endpoint minus start. Pool both directions before taking RMS.
6. **Response** uses the supplied frozen model on the estimated and true R. For each of the four feature tensors take the Euclidean norm of its difference divided by the larger of the true tensor norm and 1e-8. Average the four ratios weighted by the number of spatial sites at each stage (weights 64,16,4,1 in encoder order, divided by 85), then add 0.02 times the RMS difference of the two raw logits. There is no class decision.

For response only, `imaging.py` defines the numerical convention. Convert R to float32, normalize each spectrum to unit L1 norm, crop to the inclusive bounding box of the true mask and zero all pixels outside it before resizing. Use bilinear 224×224 sampling with half-pixel centers (output index i maps to (i+0.5)×input_size/224−0.5 along each axis, constant endpoint extension). No antialiasing or subsequent normalization. The model takes a channels-last batch [truth, estimate] in CPU evaluation mode, without augmentation. The remaining metrics use float64.

## Acceptance

There are 12 hidden instrument and tissue regimes with four independent scans apiece. For each metric, average the four scalar scan errors to get each regime score. The pooled score is the arithmetic mean of all 12 regime scores. **All** six pooled limits and **all** six local limits in **every** regime must hold simultaneously. Compare unrounded values with inclusive upper bounds. An exact tie passes. The binary reward is 1.0 for success and 0.0 otherwise.

| Error | Pooled maximum | Each regime maximum |
|---|---:|---:|
| Gain | 0.00240 | 0.00360 |
| Spectrum | 0.00440 | 0.00581 |
| Oxygen | 0.02520 | 0.03340 |
| Loads | 0.01295 | 0.01660 |
| Detail | 0.02080 | 0.02670 |
| Response | 0.01385 | 0.01990 |
