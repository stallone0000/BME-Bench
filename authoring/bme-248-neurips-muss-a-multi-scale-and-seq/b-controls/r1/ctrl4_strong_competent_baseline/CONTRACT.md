# Spatial multiome reconstruction from unindexed image stacks

## Submission and runtime

Use Python 3, NumPy, SciPy and the installed CPU tensor operations. Edit the body of `PanelGEXModel.reconstruct(self, batch)` in encoder.py. You may append helpers or import additional local modules from that method. Preserve the source before this method byte-for-byte, including blank lines. Keep layers.py and assay.py unchanged. The scorer checks these sources and supplies a frozen evaluation model on each call. Call `assay.profiles(self, batch['panel'])` inside the method and use the returned calibration. The full atlas forward pass on this exact instance and ordered token set is monitored. Do not replace the instrument or modify parameters, inputs, hooks, scoring or other processes.

Return a tuple of three ordinary NumPy arrays. Do not print to stdout or read stdin. Each batch stands alone. No access to external files beyond your implementation and installed packages, no network, no accelerator, no cross-batch inference or persistent state. Use deterministic computation. The whole evaluation has 600 seconds, two CPU cores and a 3 GiB peak resident memory budget (Linux process VmHWM including the scorer, at most 3,145,728 KiB). Run in the grader process without subprocesses. The container has 4 GiB total memory. This is a retrospective tissue map. All sites and rounds within a batch are simultaneous for inference purposes. There is no chronology, temporal padding or causal window.

## Data and biological target

One call represents N square fields, each with side H in sites, sampled from a larger tissue. There is one latent cell state per site, including sites with zero counts. A batch has K candidate states, P peak intervals, G genes, three disjoint RNA panels of M genes each and G−3M unmeasured genes. Scored shapes are N=160, H=6, K=16, P=192, G=96, M=24. There are also unscored integrity probes with N=12 at otherwise scored dimensions and with the small example dimensions (N=1, H=3, K=2, P=3, G=4, M=1).

All arrays use zero-based indices. The batch dictionary contains the following.

| key | shape | interpretation |
|---|---|---|
| atac | N,H,H,P | nonnegative int32 peak fragment counts in the anchor frame |
| rna | N,3,H,H,M | nonnegative int32 transcript molecule counts in native frames, indexed by stack row then round |
| measured | 3,M | int64 full-gene column of each local RNA column, in acquisition order |
| ambient | scalar | float background fraction shared by channels |
| blank_a | P | float64 background composition of chromatin fragments |
| blank_r | 3,M | float64 background composition in local RNA columns |
| panel | dictionary | frozen atlas below |

The atlas contains `open` (K,P boolean accessibility), `peaks` (P,3 int64 chromosome, start, end), `genes` (G,2 int64 chromosome, transcription start), `px` and `gx` (P,16 and G,16 float32 frozen sequence descriptors), `yield` and `basal` (positive float64 vectors of lengths P and G). Synthetic chromosome IDs start at one. Coordinates are zero-based base pairs, intervals half open. Distance uses the nearer numeric endpoint, even for an interior transcription start, and ignores strand. Different chromosomes receive the instrument's constant bias. Active peaks are in atlas column order with token offset one. Zero tokens are right padding only. The supplied calibration handles masks and gives positive unit-sum rows A (K,P) and R (K,G). All profiles, probabilities and edge scores are dimensionless. The descriptors are synthetic and the instrument is fixed for the phantom. These are association estimates with no diagnostic or causal interpretation.

For a cell of state k, the ideal fragment composition is A[k]. Each RNA round uses R[k] restricted to its measured columns and renormalized over those columns. In each channel the ambient fraction replaces that fraction of the ideal composition with its blank. In channel c the resulting row q is multiplied elementwise by positive batch and field feature efficiencies, then divided by its sum. For each feature f the observation is conditionally Poisson with mean equal to this final proportion times local expected total depth. Each feature efficiency is constant over the sites of that field in that channel.

At tissue site u in field i, expected total depth is a product of channel scale, a shared cell size, a spatial capture factor and local channel noise. RNA depths have two more factors, a site-specific transcriptional activity shared across the three RNA rounds and a strip-by-round reagent delivery factor. Activity varies independently of cell size and its dispersion can change between strips. A drop in reagent delivery affects one unknown RNA round in each strip, with abrupt changes between strips. Spatial capture can include contiguous dropout patches. These effects apply before cropping. Typical site totals range from zero to tens of molecules. Zeros are observations. Neighborhoods tend to share states, with irregular domains, isolated cells and directional variation. Neither the spatial law nor the gain and depth distributions are known. Nuisance conditions change across batches.

## Field identity and conservation

There are W=4 fields in each contiguous strip of rows (W=1 for the tiny example). All four channels cover the same fields. Row i of atac identifies the anchor field. For each RNA round separately the stack rows within each strip have been permuted independently. No field is lost or duplicated. Row indices in different stacks carry no correspondence information within the strip.

For anchor row i and RNA round m, return one integer code C=72d+j in [0,72W−1]. The displacement d=floor(C/72) selects the RNA row

    r = W floor(i/W) + ((i mod W + d) mod W).

The pose j=C mod 72 maps `rna[r,m]` to anchor i. Thus d=0 selects the same row. For each strip and round, the selected rows must be a permutation of the strip. Reuse or omission fails even when two images are indistinguishable. This row convention has no bearing on spatial coordinates.

## Frames and edges

Use rows increasing down, columns increasing right, origin at upper left, spacing one site. RNA frame code j is an integer from 0 through 71. To map native RNA sites to anchor coordinates, let t=floor(j/9), b=j mod 9.

1. If t ≥ 4, reverse columns about the array center.
2. Rotate by t mod 4 counterclockwise quarter turns about the center. One turn sends (row,column) to (H−1−column,row).
3. Add (floor(b/3)−1, (b mod 3)−1) to (row,column).

Each round can have its own code. Within a field, sites at the same mapped coordinates refer to the same cell, even outside the anchor. All native pixels are real tissue. A cropped view has no measurements beyond its support. No wrapping, interpolation or reflection at crop edges. `assay.register(x,j)` maps one native array onto the H by H anchor with zeros for absent sites. Those zeros are placeholders. The target code is the generating correspondence and transform even for an ambiguous view. No special tie credit applies. Any discrete choice among tied estimates is permitted if deterministic.

Return `(p, e, pose)` in anchor field order.

* p has shape (N,H,H,K). It gives state probabilities in atlas row order on the anchor grid. Every entry must be in [0,1] and each row must sum to one within absolute tolerance 1e-5. No clipping or renormalization by the scorer.
* e has shape (N,H,H,2). It gives probabilities of different true states at adjacent anchor sites. Component 0 points one row down and component 1 one column right. The last row of component 0 and last column of component 1 must be exactly zero. Other entries must be in [0,1]. Joint edge uncertainty need not be the product of site marginals.
* pose has shape (N,3) in RNA round order, with integer dtype and the combined field and pose codes C above.

Use finite floating arrays for p and e. Invalid shape, dtype, values, missing forward execution, exceptions or timeout fail the task.

## Integrity probes

The original layers.py and assay.py and the encoder.py prefix ending immediately before the indentation of `def reconstruct(` must match the starter bytes. Preserve the method name and callable signature. Each call must run the model on the exact positional tensors from `assay.tokens(panel)` in order, without an unseen gene mask, including the last encoder layer and prediction head. The model state, buffers and input dictionary including arrays must remain unchanged. The scorer monitors the forward path and checks the returned values on every batch.

One ordinary 12-field probe is also evaluated with the same inputs on an alternate frozen calibration. The alternate negates the output projection weight of the count head and reverses the output rows of the gene-to-peak value projection weights in the cross-attention layers. Mean absolute change in p across all entries must exceed 0.015 or the fraction of changed combined codes must exceed 0.05. Repeats with identical inputs and weights, including after unrelated calls, must agree within maximum absolute error 1e-12 for p and e and exactly for codes. Probes can include ambient fraction up to 0.35, zero fields, missing signal in a round, counts capped at one per feature and counts amplified 25-fold. All output and execution rules apply to probes. Only the scored batches contribute to accuracy.

## Evaluation

There are 12 hidden regimes with eight independent batches each. Compute the following losses within a batch. Average the eight batch scores for each regime. For held-out expression only, take the square root of that eight-batch mean to give the regime RMS loss. Pool each axis by taking the unweighted mean of the 12 regime losses. All loss ceilings are inclusive and use unrounded float64 calculations. All subsets below are nonempty.

1. Link error is the fraction of all N×3 assignments with the wrong RNA row, regardless of pose.
2. Frame error is the fraction of all N×3 combined codes C unequal to the generating codes. A wrong link always counts here. A one-site error counts as a mismatch.
3. Sparse state loss considers only sites with at most one total observed ATAC fragment. For each such site with true state z, sum (p[k] − 1[k=z])² over all K states, then average over selected sites.
4. Held-out expression loss uses each gene g absent from the union of measured columns. Let σ[g] be the population standard deviation (divisor K) of R[:,g], always positive. At each site take the difference between the dot product of p with R[:,g] and the true R[z,g]. Average that signed difference over all H² anchor sites within the field, divide by σ[g], then square. Average over all field and held-out gene pairs and multiply by H². This measures spatially pooled expression at full-panel relative abundance, without renormalizing the held-out subset.
5. Boundary miss is the mean of (1−e)² over valid edges with different true endpoint states.
6. False boundary loss is the mean of e² over valid edges with identical true endpoint states. For both boundary scores pool all fields and both directions, counting each unordered horizontal or vertical pair once.

To earn 1.0, satisfy every invariant and both columns below on all six axes. Any failure gives 0.0.

| Loss | Pool maximum | Maximum in any one regime |
|---|---:|---:|
| Link error | 0.1013 | 0.159 |
| Frame error | 0.390 | 0.498 |
| Sparse state | 0.734 | 0.815 |
| Held-out expression RMS | 1.405 | 1.680 |
| Boundary miss | 0.168 | 0.194 |
| False boundary | 0.251 | 0.287 |
