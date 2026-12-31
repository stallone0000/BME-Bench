# Chest subtraction study contract

## Scope

The lab uses a digital projection phantom. A study is a single frontal reconstruction in log-attenuation difference units. Positive change means greater attenuation. Each row in a structured report is an encoded observation from one sentence. One or more observations may have no current image support. Estimate support for each row, spatial evidence and integrated attenuation. A separate report-only test measures how well the representation preserves local image structure. This is a phantom benchmark with no patient-care use.

## Calls and information boundaries

Edit below the first `# === extension ===` in both modules. The verifier checks the bytes preceding each marker and the presence of the marker. The supplied readers run in an independent process. Keep both file names and the extension markers intact. You may add Python files under /workspace and use installed packages. The evaluation imports your modules from /workspace with Python 3, runs on two CPU cores offline and reuses the interpreter. Only these two function returns are accepted. Do not read the tests, probe other processes, use external files or services as data, or infer answers from invocation order. Use deterministic computation. Only the current call's arguments may determine its result. Memoization by archive contents is allowed. On replay of the first site after all sites, the maximum absolute difference must be at most 0.00001 separately for predicted covariance, M, F and p.

The inputs are the only available data. The evaluation runs in a 4096 MiB container with no GPU. Each site invokes forecast once followed by four calls to propose. All arguments are C-contiguous NumPy float32 arrays. Outputs may be real NumPy arrays or CPU tensors, converted to contiguous float32. B denotes the number of studies in the current call.

* `alignment.forecast(cal_images, cal_reports, reports)` returns a nonnegative projection proxy of shape (B,64,64). Its patch covariances are scored. Reports describe separate held-out studies acquired under the calibration protocol. Their images are never supplied.
* `encoder.propose(cal_images, cal_reports, images, reports)` returns the five arrays described below. It receives fresh copies of the same calibration archive plus the next disjoint packet of paired test studies. These images are unavailable until the first return. A study and its report share a batch index. You may use the whole input batch. Each packet is one acquisition run with interleaved programs. The return is final before the next packet becomes available. No future packets or feedback are supplied.

The archive holds 96 calibration pairs at a site. There are 256 report-only studies and four packets of 64 paired studies per site. The tiny smoke check uses smaller arrays and checks the interface only. Shapes are (count,64,64) for images and (count,4,6) for reports. Rows occur in arbitrary order without padding. There are four rows even if some findings are unsupported.

## Acquisition and targets

The field of view has 64 by 64 pixels at 4 mm pitch. Index an image as [y,x], origin at the top left pixel centre, x increasing toward the patient's left, y inferior. Pixel centres have integer coordinates 0 through 63. Row-major flattening uses 64y+x. Report coordinates are continuous in a nominal frontal frame with the same units and axis directions. Each row contains, in order,

* x and y of a nominal opacity centre in pixels
* two positive Gaussian standard deviations in pixels along the primary and transverse axes
* orientation in radians from +x toward +y of the primary axis
* positive peak change in dimensionless log attenuation.

The phantom models superposed focal and band-like lung opacities. An individual clean component is an elliptical Gaussian sampled at the detector centres, with the reported descriptors subject to acquisition and observation error. At offsets r and s along its actual principal axes the value is peak × exp(−((r/σ₁)² + (s/σ₂)²)/2). At one standard deviation on either principal axis the change is exp(−1/2) times its peak. Clip the field of view without wrapping, extrapolation, padding or integral compensation. Components add in log space. There are two nominal observations in each lung, separated within a lung in the report frame. Report centres lie within the detector's interior, primary widths are 1.8–5 pixels, transverse widths 0.88–3.45 pixels and nominal peaks 0.058–0.12. The transverse axis is perpendicular. Angles differing by π describe the same axis.

Each site has a fixed smooth spatial misregistration that can differ between lungs, with displacement of several pixels. The phantom inserts are mounted at different depths on an oblique stage. Depth correlates with nominal peak, so even a fixed site has parallax that depends on peak as well as position. The centroid can also be offset from its mount by up to about three pixels. This site-specific bias depends on lung, orientation and elongation and is small for circular inserts. Local distortion, magnification, orientation and position-dependent attenuation response also differ between sites. These effects persist across the site's archive and both test cohorts. Individual centres, widths, angles and peaks have additional random errors. Archive images contain all four rows with weak measurement noise (about 0.003 RMS) and small descriptor errors (roughly 0.23 pixel per coordinate, 5% in scale and peak, 0.06 radian in angle). The report-only target is the corresponding noise-free sum for held-out studies, including individual deviations.

### Paired reconstruction

The stage runs two different motion programs interleaved in each packet. Each study uses one program for all four rows. Each program occurs in 24–40 studies, shuffled without labels. Programs reset at each packet boundary. Both current and prior acquisition refer to the same nominal report. Two to four rows have current support. Each prior row can be present or absent independently of current support. A resolved opacity can still have a strong prior. The paired image is a signed combination of log projections.

For study i, let T_j be the clean **sharp current midpoint** Gaussian for row j in that study, before instrument gain. It includes the site's calibrated response, midpoint motion and individual deviations. Let R_j be the corresponding sharp prior in the calibration frame, with independent small errors. Each absent component is identically zero. At every detector sample u = (x,y) the stored signal is

    I(u) = (g/2) sum_j [T_j(u−h) + T_j(u+h)] + b sum_j R_j(u) + N(u).

The two equal pulses sample the same continuous footprint at opposite offsets h. Evaluate each Gaussian before cropping to the detector. A pulse may move part of an opacity out of view. No periodic wrap, rescaling of cropped pulses or extra displacement of the prior occurs. Only the midpoint T_j sampled on the detector defines support, spatial and attenuation targets. No motion, gain, label or prior estimates are returned.

* Each program translates the calibrated centres by 4–8 pixels. The two translation directions differ from opposition by at most 0.58 radians. Each study has an additional common random trigger displacement (about 0.8 pixel standard deviation per coordinate), plus independent centre errors (about 0.7 pixel per coordinate). Midpoint centres saturate near the detector edges. In either coordinate z, use z unchanged on [5.5,57.5]. Outside this interval let e be the nearest endpoint and use e + 2 tanh((z−e)/2).
* The pulse separation 2‖h‖ is 5–7.5 pixels. The unsigned acute angle between the pulse axis and the translation axis is at least 0.82 radians. The translation, h, current gain g and prior weight b are common within a program. One program has g in [0.70,0.86], the other in [1.14,1.30]. Both have the same sign of b within a packet, with separate magnitudes in [0.35,0.90]. Negative b can cancel current findings. Positive b leaves bright ghosts.
* Independent current deviations typically have 11–14% scatter in widths and peak and 0.12–0.15 radians in orientation. If the sampled midpoint mass would exceed 27.5, the insert peak is reduced proportionally to cap it at 27.5 before generating either pulse or target.
* N includes nonuniform subtraction bias, residual ribs and soft tissue, devices, unreported opacities and correlated measurement noise. Noise is typically around 0.008–0.009 RMS before the additional structured artifacts. These signals can overlap both exposures and have no attribution to report rows. The six stress conditions emphasize strong oblique distortion, cancellation, additive persistence, peripheral clipping, anatomical and device clutter, and compound crowding with larger errors. No correspondence labels, site parameters, acquisition settings, nuisance parameters or component images are supplied.

## Fixed readout

Return `(queries, keys, mass, words, visual)` in that order.

| Array | Shape | Interpretation |
| --- | --- | --- |
| queries | B × 4 × 8 | projected visual queries |
| keys | B × 4096 × 8 | projected detector features in row-major order |
| mass | B × 4 | integrated attenuation in log units summed over sampled pixels, one per visual slot |
| words | B × 4 × 8 | sentence embeddings in input row order |
| visual | B × 5 × 8 | observation embeddings in query order, then one no-support embedding |

The four visual slots are unordered. Their order must agree across queries, mass and the first four visual rows. No sorting or assignment by the evaluator occurs. The exact fixed readers are in the two source files. For each image, spatial weights A are the row softmax of queries times transposed keys divided by √8. Row association weights W are the row softmax of words times transposed visual divided by 0.1. Softmax includes every column, giving equal weights to equal scores. W must be finite. For every study the sum over sentences of W[j,k] for each of the four real slots k must be at most 1.0001, including numerical tolerance. This prevents allocating more than one copy of a slot's integrated attenuation across the report. The no-support slot has unlimited capacity. The fifth column of W contributes zero to all outputs. For sentence j and detector sample u the spatial map M is the sum over slots k of W[j,k] A[k,u]. The field F uses the same sum with an additional factor mass[k] in each term. The support p is the same association-weighted readout of the constant-one feature pooled over pixels. In exact arithmetic p is the sum of M. The eight pooled channels use [x, y, x², y², xy, 1, I, I²] as values. All must be finite. Only the sixth channel p is scored.

The covariance reader partitions each proxy or clean image into 64 nonoverlapping 8 by 8 patches anchored at the origin, row-major at both levels. Subtract each patch's own sample mean, take pairwise inner products at identical within-patch offsets, divide by 63 and retain the strict upper triangle in increasing first then second index. No normalization across studies is applied.

All inputs to the readers and all readouts must be finite. Each mass must be in [0,30], each proxy pixel in [0,0.8] and each sentence field F pixel in [0,0.35]. Each p must lie in [0,1.00001] and agree with sum(M) within 0.00001 inclusive. No invalid site may be dropped. Violations, worker errors, altered fixed readers or timeout yield zero. The sum of the verifier and worker peak resident sizes (Linux VmHWM) must be at most 3072 MiB. The verifier allows 900 seconds including setup, with an 875 second inner evaluation limit.

## Metrics

The reader and slot capacity check use float32. All metric reductions after the float32 readouts use float64. The clean paired targets use float64 and covariance inputs use float32. Norms are Euclidean over all indicated entries. Within a site let T be the clean detector contribution for each row, S the set of rows with strictly positive total T and U its complement. Both sets are nonempty. Let d = max(sum(M), 10⁻¹²) for each row. Sums within a map run over all detector pixels.

* **Covariance** is the norm of the difference between predicted and target covariance vectors over all held-out images divided by the norm of the targets.
* **Miss** is the root mean square of 1−p over S.
* **False** is the root mean square of p over U.
* **Field** is the norm of the difference between summed F and summed T divided by the norm of summed T. Sum the four rows per study before taking norms across the paired cohort.
* **Spatial** is the mean over S of 1 minus the sum of the pixelwise minima of M/d and T/sum(T).
* **Contrast** is the mean over S of ‖F/d − T‖ divided by ‖T‖, with both norms taken separately for each row.

Each regime averages independent sites equally, separately for every metric. The anatomical and device clutter regime and the compound crowding regime each have six sites. The other four regimes have three sites each, giving 24 sites overall. Pooled values are unweighted means of the six regime values. A score of 1 requires all bounds below, inclusive, using unrounded values. Otherwise the score is 0.

| Error | Pooled maximum | Maximum in any regime |
| --- | ---: | ---: |
| Covariance | 0.257 | 0.265 |
| Miss | 0.197 | 0.236 |
| False | 0.337 | 0.441 |
| Field | 0.480 | 0.563 |
| Spatial | 0.189 | 0.215 |
| Contrast | 0.389 | 0.444 |
