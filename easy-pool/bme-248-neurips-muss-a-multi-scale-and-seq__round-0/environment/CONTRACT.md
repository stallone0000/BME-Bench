# Spatial count reconstruction

## Submission and runtime

Use Python 3, NumPy, SciPy and the installed CPU tensor operations. Edit the body of `PanelGEXModel.reconstruct(self, batch)` in encoder.py. You may append helpers or import additional local modules from that method. Preserve the source before this method byte-for-byte, including blank lines. Keep layers.py and assay.py unchanged. The scorer checks these sources and calls the method on a fresh frozen evaluation model for each batch. Call `assay.profiles(self, batch['panel'])` inside the method and use the returned calibration. The full atlas forward pass on this exact instance and ordered token set is monitored. Do not replace the instrument or modify parameters, inputs, hooks, scoring or other processes.

Return a tuple of three ordinary NumPy arrays. Do not print to stdout or read stdin. Each batch stands alone. No access to external files beyond your implementation and installed packages, no network, no accelerator, no cross-batch inference or persistent state. Use deterministic computation. The whole evaluation has 600 seconds, two CPU cores and a 3 GiB working budget. This is a retrospective tissue map. All sites and rounds within a batch are simultaneous for inference purposes. There is no chronology, temporal padding or causal window.

## Data and biological target

One call represents N independent square fields, each with side H in sites, sampled from a larger tissue. There is one latent cell state per site, including sites with zero counts. A batch has K candidate states, P peak intervals, G genes, three disjoint RNA panels of M genes each and G−3M unmeasured genes. Scored shapes are N=160, H=6, K=16, P=192, G=96, M=24. The tiny public example uses smaller dimensions.

All arrays use zero-based indices. The batch dictionary contains the following.

| key | shape | interpretation |
|---|---|---|
| atac | N,H,H,P | nonnegative int32 peak fragment counts in the anchor frame |
| rna | N,3,H,H,M | nonnegative int32 transcript molecule counts in each native frame |
| measured | 3,M | int64 full-gene column of each local RNA column, in acquisition order |
| ambient | scalar | float background fraction shared by channels |
| blank_a | P | float64 background composition of chromatin fragments |
| blank_r | 3,M | float64 background composition in local RNA columns |
| panel | dictionary | frozen atlas below |

The atlas contains `open` (K,P boolean accessibility), `peaks` (P,3 int64 chromosome, start, end), `genes` (G,2 int64 chromosome, transcription start), `px` and `gx` (P,16 and G,16 float32 frozen sequence descriptors), `yield` and `basal` (positive float64 vectors of lengths P and G). Synthetic chromosome IDs start at one. Coordinates are zero-based base pairs, intervals half open. Distance uses the nearer numeric endpoint, even for an interior transcription start, and ignores strand. Different chromosomes receive the instrument's constant bias. Active peaks are in atlas column order with token offset one. Zero tokens are right padding only. The supplied calibration handles masks and gives positive unit-sum rows A (K,P) and R (K,G). All profiles, probabilities and edge scores are dimensionless. The descriptors are synthetic and the instrument is fixed for the phantom. These are association estimates with no diagnostic or causal interpretation.

For a cell of state k, the ideal fragment composition is A[k]. Each RNA round uses R[k] restricted to its measured columns and renormalized over those columns. In each channel the ambient fraction replaces that fraction of the ideal composition with its blank. Unknown positive feature efficiencies distort these proportions within a field and channel before renormalization. Counts fluctuate by Poisson sampling. A common cell-size effect contributes to depth across acquisitions. Channel-specific noise and spatially correlated capture loss also affect depth. Typical site totals range from zero to tens of molecules. Zeros are observations. Neighborhoods tend to share states, with irregular domains, isolated cells and directional variation. Neither the spatial law nor the gain and depth distributions are known. Nuisance conditions change across batches.

## Frames and edges

Use rows increasing down, columns increasing right, origin at upper left, spacing one site. RNA frame code j is an integer from 0 through 71. To map native RNA sites to anchor coordinates, let t=floor(j/9), b=j mod 9.

1. If t ≥ 4, reverse columns about the array center.
2. Rotate by t mod 4 counterclockwise quarter turns about the center. One turn sends (row,column) to (H−1−column,row).
3. Add (floor(b/3)−1, (b mod 3)−1) to (row,column).

Each round can have its own code. Sites at the same mapped coordinates refer to the same cell, even outside the anchor. All native pixels are real tissue. A cropped view has no measurements beyond its support. No wrapping, interpolation or reflection at crop edges. `assay.register(x,j)` maps one native array onto the H by H anchor with zeros for absent sites. Those zeros are placeholders. The target code is the generating transform even for an ambiguous view. No special tie credit applies. Any discrete choice among tied estimates is permitted if deterministic.

Return `(p, e, pose)` in the original field order.

* p has shape (N,H,H,K). It gives state probabilities in atlas row order on the anchor grid. Every entry must be in [0,1] and each row must sum to one within absolute tolerance 1e-5. No clipping or renormalization by the scorer.
* e has shape (N,H,H,2). It gives probabilities of different true states at adjacent anchor sites. Component 0 points one row down and component 1 one column right. The last row of component 0 and last column of component 1 must be exactly zero. Other entries must be in [0,1]. Joint edge uncertainty need not be the product of site marginals.
* pose has shape (N,3) in RNA round order, with integer dtype and the codes above.

Use finite floating arrays for p and e. Invalid shape, dtype, values, missing forward execution, exceptions or timeout fail the task.

## Evaluation

There are 12 hidden regimes with eight independent batches each. Compute the following losses within a batch. Average the eight batch scores for each regime. For held-out expression only, take the square root of that eight-batch mean to give the regime RMS loss. Pool each axis by taking the unweighted mean of the 12 regime losses. All comparisons are inclusive using unrounded float64 calculations. All subsets below are nonempty.

1. Frame error is the fraction of all N×3 codes unequal to the true native-to-anchor code. A one-site error counts as a mismatch.
2. Sparse state loss considers only sites with at most one total observed ATAC fragment. For each such site with true state z, sum (p[k] − 1[k=z])² over all K states, then average over selected sites.
3. Held-out expression loss uses each gene g absent from the union of measured columns. Let σ[g] be the population standard deviation (divisor K) of R[:,g], always positive. At each site take the difference between the dot product of p with R[:,g] and the true R[z,g]. Average that signed difference over all H² anchor sites within the field, divide by σ[g], then square. Average over all field and held-out gene pairs and multiply by H². This measures spatially pooled expression at full-panel relative abundance, without renormalizing the held-out subset.
4. Boundary miss is the mean of (1−e)² over valid edges with different true endpoint states.
5. False boundary loss is the mean of e² over valid edges with identical true endpoint states. For both boundary scores pool all fields and both directions, counting each unordered horizontal or vertical pair once.

To earn 1.0, satisfy every invariant and both columns below on all five axes. Any failure gives 0.0.

| Loss | Pool maximum | Maximum in any one regime |
|---|---:|---:|
| Frame error | 0.210 | 0.300 |
| Sparse state | 0.650 | 0.800 |
| Held-out expression RMS | 1.218 | 1.380 |
| Boundary miss | 0.144 | 0.165 |
| False boundary | 0.278 | 0.335 |
