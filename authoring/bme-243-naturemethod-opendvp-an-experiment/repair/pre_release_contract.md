# Paired spatial proteome reconstruction

## Biological target

Each assay covers a primary tumor section (slide 0) and a local recurrence (slide 1). In each section there are three pre-annotated cellular neighborhoods, called niches here. Codes 0, 1 and 2 mean tumor enriched, interface and immune enriched. A sample is one contiguous laser-collected region of approximately 25,000 square micrometres containing 100 phenotyped cells. These are synthetic, curated regions. No inference about a patient or choice of treatment is involved.

Estimate two latent quantities for each retained sample–protein pair, including non-detections.

* X is the biological abundance on a log2 intensity scale, before technical distortion. It includes the effect of the cell mixture. The three cell populations contribute on the linear abundance scale. Expect coordinated expression programs over tissue, heterogeneous markers and changes between slides which can be common across niches or specific to one niche. Many proteins are insensitive to individual programs. There is also individual site variation.
* A is the log2 response of this acquisition relative to the geometric mean technical response for that protein over **all** sites in the assay. Positive A makes an otherwise identical sample read higher. The clean instrument signal is X + A. Technical effects include sample-wide recovery, variation smooth in elution time and differences among isolation windows. They can drift with acquisition order, change abruptly between runs and differ systematically by slide. Protein ordering by acquisition characteristics has no intended biological meaning.

Quantitative noise affects detections. Some detections also have substantial positive interference from co-eluting ions. Neither effect belongs in A. Weak instrument signal is more likely to be missing. Stochastic losses and contiguous elution gaps also occur. A missing value means unknown intensity. The unobserved interference indicator partitions the detections for grading. The objective is to recover the full signal, including genuine strong local responses, while removing technical changes.

## Library boundary

Work in /workspace. The fixed pipeline calls the following functions, in order, separately for each assay.

1. In coverage_qc.py, implement `def calibrate(adata):` returning A. The input is a private copy of the filtered AnnData with raw readings in X.
2. In recovery.py, implement `def recover(adata):` returning biological X. Here adata.layers["raw"] contains the filtered raw readings Y, adata.layers["response"] contains the exact output from step 1, and adata.X is Y minus that response. Missing entries remain NaN. No mutations of the first input propagate.

In each file preserve every byte **before** the respective `def calibrate(` or `def recover(` marker and retain that marker. Include additional definitions after the entry point. You may also add local Python modules with new names. The two protected prefixes, pipeline.py and import_matrix.py are checked by digest. Keep the original functions active. Do not replace them dynamically, modify the runner or access verifier files, other assays or external data. Only these two return values are evaluated. Use deterministic, independent per-assay computation. The runner imports once in an unprivileged CPU process using isolated Python with /workspace on the module path. Make your files world-readable. On repeating an assay after the others, the maximum absolute difference for each output must be at most 1e-10. The case calls are sequential, with NumPy's legacy random state seeded to zero at each start. Seed any other randomness yourself. Use at most two cores and 3 GiB. Budget 500 seconds for the entire worker including imports and file reads, within the overall 600 second verification limit.

### Axes and units

* Each hidden assay contains 216 rows, 36 in each slide–niche combination. Each row is one instrument run. The matrix column order in the input protein-group file sets the AnnData row order and chronological acquisition order, starting at index 0. There is no temporal prediction requirement. Both slides are available in full.
* The tab-delimited input has Protein.Group, Protein.Names, Genes and RT, followed by sample columns. The fixed reader excludes contaminants and missing gene labels, indexes by the first gene symbol and aligns metadata by File.Name. The initial panel has 720 noncontaminant proteins. Retain proteins with at least 70% finite values in **any** niche, combining both slides within niche (at least 51 of 72 sites). A retained protein may have zero detections in a slide–niche group or across an entire other niche. The fixed coverage function does this before either hook. Protein order is the original file order after exclusions. No further reordering, filtering or downsampling is permitted in returned arrays.
* For n rows and p retained proteins, adata.X is dense float64 of shape (n,p). Raw intensities are already log2, with NaN for non-detection. adata.var["RT"] is the numeric normalized retention coordinate in [0,1] over a single gradient. The endpoints are distinct. adata.var["Protein.Names"] contains categorical isolation windows W0 through W9. Window labels carry no distance. IDs are opaque.
* adata.obs columns slide, niche, tumor, immune and stroma are integers. The last three are counts summing to 100. Columns x and y are centroid positions in micrometres, from the upper left of each slide, x rightwards and y downwards. Slides have independent frames without point correspondence. Distances use float64 hypot of the differences of the recorded coordinates. Only equal computed distances tie. No wrapping, padding, virtual sites or inter-slide edges enter the score.
* Both outputs must be finite float64 NumPy ndarrays of shape (n,p). Require absolute A at most 8, absolute arithmetic column means of A at most 1e-7, and X in [0,40]. These limits apply to all entries, including imputed sites. No validity mask or abstention is accepted.

## Evaluation

For an array of errors, RMSE is the square root of the arithmetic mean of squared entries over the specified set, with equal weight per entry. Compute six errors per assay using the same retained panel for predictions and latent truth.

1. Response RMSE compares A on all entries.
2. Missing RMSE compares X on non-detections.
3. Interference RMSE compares X on detections with additional ion interference.
4. Clean RMSE compares X on all other detections, including ordinary measurement noise in the input.
5. Contrast RMSE compares the 3 by p matrices of niche-specific change. For each niche and protein subtract the slide 0 mean of X from the slide 1 mean of X within that niche. Use arithmetic means in log2 units over all sites in each group.
6. Spatial RMSE compares the 2 by p matrices of within-slide Moran's I for X. For each slide and protein let z be its vector of log2 values minus its mean across that slide, pooling all niches. For each site i let b_i be the mean z of its eight nearest other centroids in that slide by Euclidean distance, ties by increasing original row index. The statistic is sum_i(z_i b_i) / sum_i(z_i squared), defined as zero for zero denominator. Neighbors are directed. No permutation test or variance correction applies.

For each metric first average the three assay RMSEs in each of 12 regimes, then average the 12 regime scores. The worst score is the maximum of the 12 regime means for that metric. Every pooled and worst score must be at or below the corresponding ceiling, using unrounded float64 values. A violated limit, invalid result, failed integrity check or execution error yields 0.0. Passing all checks yields 1.0.

| Error | Pooled ceiling | Worst ceiling |
| --- | ---: | ---: |
| Response | 0.0705 | 0.0815 |
| Missing | 0.1240 | 0.1350 |
| Interference | 0.1180 | 0.1275 |
| Clean | 0.1065 | 0.1150 |
| Contrast | 0.0515 | 0.0655 |
| Spatial | 0.1100 | 0.1320 |

The smaller smoke fixture checks shapes and imports only. Its values have no role in calibration or scoring.
