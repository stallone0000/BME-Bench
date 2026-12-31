# Chest subtraction study contract

## Scope

The lab uses a digital projection phantom. A study is a single frontal log-attenuation difference image after subtraction of a reference exposure. Positive change means greater attenuation. Each row in a structured report is an encoded observation from one sentence. One or more observations may have no current image support. Estimate support for each row, spatial evidence and integrated attenuation. A separate report-only test measures how well the representation preserves local image structure. This is a phantom benchmark with no patient-care use.

## Calls and information boundaries

Edit below the first `# === extension ===` in both modules. The verifier checks the bytes preceding each marker and the presence of the marker. The supplied readers run in an independent process. You may add Python files under /workspace and use installed packages. The evaluation imports your modules from /workspace with Python 3, runs on two CPU cores offline and reuses the interpreter. Only these two function returns are accepted. Do not read the tests, probe other processes, use external files or services as data, or infer answers from invocation order. Use deterministic computation. No cross-site state or dependence on previous cases is allowed.

Each site invokes the following in order. All arguments are C-contiguous NumPy float32 arrays. Outputs may be real NumPy arrays or CPU tensors, converted to contiguous float32. B denotes the number of studies in the current call.

* `alignment.forecast(cal_images, cal_reports, reports)` returns a nonnegative projection proxy of shape (B,64,64). Its patch covariances are scored. Reports describe separate held-out studies acquired under the calibration protocol. Their images are never supplied.
* `encoder.propose(cal_images, cal_reports, images, reports)` returns the five arrays described below. It receives fresh copies of the same calibration archive plus a disjoint paired test cohort. These images are unavailable until the first return. A study and its report share a batch index. You may use the whole input batch. There is no sequence, clock, streaming window or inter-study correspondence.

The archive holds 128 calibration pairs at a site. Both test cohorts have 256 studies per site. The tiny smoke check uses smaller arrays and checks the interface only. Shapes are (count,64,64) for images and (count,4,6) for reports. Rows occur in arbitrary order without padding. There are four rows even if some findings are unsupported.

## Acquisition and targets

The field of view has 64 by 64 pixels at 4 mm pitch. Index an image as [y,x], origin at the top left pixel centre, x increasing toward the patient's left, y inferior. Pixel centres have integer coordinates 0 through 63. Row-major flattening uses 64y+x. Report coordinates are continuous in a nominal frontal frame with the same units and axis directions. Each row contains, in order,

* x and y of a nominal opacity centre in pixels
* two positive Gaussian standard deviations in pixels along the primary and transverse axes
* orientation in radians from +x toward +y of the primary axis
* positive peak change in dimensionless log attenuation.

The phantom models superposed focal and band-like lung opacities. An individual clean component is an elliptical Gaussian sampled at the detector centres, with the reported descriptors subject to acquisition and observation error. At one standard deviation on either principal axis the change is exp(−1/2) times its peak. Clip the field of view without wrapping, extrapolation, padding or integral compensation. Components add in log space. There are two nominal observations in each lung, separated within a lung in the report frame. Report centres lie within the detector's interior, primary widths are 1.8–5 pixels, transverse widths 0.88–3.45 pixels and nominal peaks 0.058–0.12. The transverse axis is perpendicular. Angles differing by π describe the same axis.

Sites have distinct smooth spatial misregistration, which may differ between lungs and shift a finding by several pixels. Magnification and position-dependent attenuation calibration also vary by site. These systematic effects persist across that site's archive and both test cohorts. Individual centres, widths, angles and peaks have additional random errors. Archive images contain the summed signal from all four rows with weak measurement noise and small descriptor errors. The report-only target is the corresponding **noise-free sum** for the held-out studies, including their individual deviations.

The paired test cohort has larger observation errors and a changing background. Two to four rows per image have support. Other rows contribute exactly zero, irrespective of their nominal peak. Unreported opacities, nonuniform subtraction bias, residual anatomy, devices and measurement noise can occur and do not count toward any row. Quantitative targets exclude all such nuisance signals. Input pixels can be negative. No correspondence labels, nominal-to-detector transformation, nuisance parameters or component images are supplied.

## Fixed readout

Return `(queries, keys, mass, words, visual)` in that order.

| Array | Shape | Interpretation |
| --- | --- | --- |
| queries | B × 4 × 8 | projected visual queries |
| keys | B × 4096 × 8 | projected detector features in row-major order |
| mass | B × 4 | integrated attenuation in log units summed over sampled pixels, one per visual slot |
| words | B × 4 × 8 | sentence embeddings in input row order |
| visual | B × 5 × 8 | observation embeddings in query order, then one no-support embedding |

The four visual slots are unordered. Their order must agree across queries, mass and the first four visual rows. No sorting or assignment by the evaluator occurs. The exact fixed readers are in the two source files. For each image, spatial weights A are the row softmax of queries times transposed keys divided by √8. Row association weights W are the row softmax of words times transposed visual divided by 0.1. Softmax includes every column, giving equal weights to equal scores. The fifth column of W contributes zero to all outputs. For sentence j and detector sample u the spatial map M is the sum over slots k of W[j,k] A[k,u]. The field F uses the same sum with an additional factor mass[k] in each term. The support p is the same association-weighted readout of the constant-one feature pooled over pixels. In exact arithmetic p is the sum of M. Other pooled features are diagnostic.

The covariance reader partitions each proxy or clean image into 64 nonoverlapping 8 by 8 patches anchored at the origin, row-major at both levels. Subtract each patch's own sample mean, take pairwise inner products at identical within-patch offsets, divide by 63 and retain the strict upper triangle in increasing first then second index. No normalization across studies is applied.

All inputs to the readers and all readouts must be finite. Each mass must be in [0,30], each proxy pixel in [0,0.8] and each sentence field F pixel in [0,0.35]. Each p must lie in [0,1.00001] and agree with sum(M) within 0.00001 inclusive. No invalid site may be dropped. Violations, worker errors, altered fixed readers or timeout yield zero. Stay within 3 GiB combined memory including the harness. The verifier allows 600 seconds including setup, with a 575 second inner evaluation limit.

## Metrics

All reductions after the float32 readouts use float64. Norms are Euclidean over all indicated entries. Within a site let T be the clean detector contribution for each row, S the set of rows with strictly positive total T and U its complement. Both sets are nonempty. Let d = max(sum(M), 10⁻¹²) for each row. Sums within a map run over all detector pixels.

* **Covariance** is the norm of the difference between predicted and target covariance vectors over all held-out images divided by the norm of the targets.
* **Miss** is the root mean square of 1−p over S.
* **False** is the root mean square of p over U.
* **Field** is the norm of the difference between summed F and summed T divided by the norm of summed T. Sum the four rows per study before taking norms across the paired cohort.
* **Spatial** is the mean over S of 1 minus the sum of the pixelwise minima of M/d and T/sum(T).
* **Contrast** is the mean over S of ‖F/d − T‖ divided by ‖T‖, with both norms taken separately for each row.

Each of 12 regimes averages two independent sites equally, separately for every metric. Pooled values are unweighted means of the 12 regime values. A score of 1 requires all bounds below, inclusive, using unrounded values. Otherwise the score is 0.

| Error | Pooled maximum | Maximum in any regime |
| --- | ---: | ---: |
| Covariance | 0.315 | 0.345 |
| Miss | 0.265 | 0.335 |
| False | 0.388 | 0.490 |
| Field | 0.460 | 0.540 |
| Spatial | 0.195 | 0.236 |
| Contrast | 0.395 | 0.480 |
