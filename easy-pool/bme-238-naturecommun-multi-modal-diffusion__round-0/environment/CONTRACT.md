# Paired profile cache

## Integration

The working directory is `/workspace`. Edit both `diffusion.py` and `cell.py`. Keep the existing class names and inheritance from `backbone.GaussianDiffusion` and `backbone.CrossAttentionBlock_cell`, respectively. Leave `backbone.py` byte-identical. You may add local helper modules or native code. Build any required binaries during your work. The service imports your modules using Python 3 with the workspace on its search path. It calls the two methods below, with no separate executable or training phase. The test process has no network or GPU, two CPU cores, and a 600 s time limit for the entire verification. Keep total memory under 3 GiB. Use deterministic computations. Do not inspect or change the verifier, intercept calls, or modify inputs or model parameters.

## Input and scope

One call is one paired cell. The test covers 12 cohorts of 48 cells each, spanning changes in counts, accessibility, cell mixtures, signal strength, noise levels and projection parameters. Profiles originate from overdispersed RNA counts and binary peak calls with shared latent programs. Each assay is embedded separately. `Profile.path` defines how a clean embedding and a fixed assay-specific Gaussian draw yield the normalized trajectory. The two trajectories share the clock. All required states are provided. No re-encoding or sampling is requested.

* `rna` and `atac` are real CPU torch.float64 tensors of shape (T,N), in that order. T=5 and N=24 in grading. Rows are supplied in decreasing noise schedule index (0 through 999, inclusive, with 0 the first corruption step). Columns are distinct latent features within each modality. There is no correspondence implied by equal column numbers. Units are dimensionless. Each row is centered and has population variance at most one. All entries are finite.
* All T rows are available for planning. There are no past or future cells to consult. There is no padding, interpolation, wrapping, time weighting or missing input. Indexing starts at zero. All cells are independent.
* `block` is a `Cell().double().eval()` with loaded, bias-free projections, exactly as declared in `backbone.py`. In its inherited `_forward`, video denotes RNA and audio denotes ATAC. The two inputs there have shape (T,1,N). The first two returns are the dense residual states, the next two the original inputs, and the last two the directed probability tables of shape (T,N,N), with query on the first feature axis. The feature dimension for the projections is 64.
* Write cR for the inner product of the flattened q_rna and k_atac weights divided by 8 and cA for the reverse pair. Their absolute values are between 0.15 and 0.45. The inner products of trans_rna with v_atac and trans_atac with v_rna have magnitude 0.8. Use the actual signed weights. The smoke fixture only checks interface shapes and uses a smaller randomly initialized block.

## Required outputs

Two workers process independent cells concurrently. The service creates a fresh profile and block for each cell. It calls the following interfaces under torch.no_grad. Any derivative is defined mathematically regardless of that context.

1. `Profile().plan(block, rna, atac, degree)` returns one CPU torch.float64 tensor W of shape (2,N,N). The integer degree is 8. Both slices are in **RNA row, ATAC column** order. W[0] weights messages received by RNA, W[1] weights messages received by ATAC. Each slice must have exactly the same positive locations. Zero means absent. Each present weight must be at least 1e-7. W[0] rows and W[1] columns must each sum to one with absolute error at most 1e-9. All entries must be finite and nonnegative. Exactly N times degree distinct pairs must be present. Every feature on either side must have at least four incident pairs. There is no other degree bound beyond N. This dense storage format transports a sparse certificate. The same graph and both sets of weights apply at every time. Any feasible choice among ties is allowed.
2. `block.sparse(rna, atac, W)` returns a tuple (R,A,DR,DA) of four finite CPU torch.float64 tensors of shape (T,N). R and A are the residual states of the inherited block restricted to this certificate. More precisely, for the RNA update the directed probability table is proportional to the dense table times W[0] elementwise, normalized to sum to one for each time and query. For the ATAC update the multiplier in query-major order is W[1] transposed. All other operations and parameters are unchanged. Both directions refer to the original inputs at that time. There is no feedback of R into A or between rows. The cache budget counts supported pairs, independent of any temporary storage during planning.
3. DR[t,i] is the partial derivative of R[t,i] with respect to rna[t,i]. DA uses A and atac in the same convention. These include the residual identity. Hold every other input, the block and the entire plan fixed. Differentiate at the supplied normalized coordinates, without differentiating through normalization. The verifier independently reconstructs both sparse states and both derivative diagonals. Maximum absolute discrepancy across all four tensors must be at most 1e-8.

The public `smoke.py` has T=2, N=8, degree=3 and only checks tensor interfaces. The four-neighbor minimum and numeric scoring apply only to grading inputs.

## Scoring

The service computes all scores from the returned plan using the frozen operators in float64. Stars denote results of the full dense block with the same inputs and derivative convention. For each cell let rms denote the square root of the arithmetic mean of squared entries over both time and features. The first four scores are

| Measure | Per-cell error |
|---|---|
| RNA response | `rms(R − R*) / 0.8` |
| ATAC response | `rms(A − A*) / 0.8` |
| RNA sensitivity | `rms(DR − DR*) / (0.8 × abs(cR))` |
| ATAC sensitivity | `rms(DA − DA*) / (0.8 × abs(cA))` |

The fifth score measures error after the two assay likelihood heads. Each cohort has fixed held-out diagnostic heads used only by the verifier. They are linear projections to 144 genes and 288 peaks with biases, followed by the frozen `Decoder.decode`. The weights are tied to the respective assay embedding matrices (independent standard Gaussian entries before unit column normalization, then scaled by 0.7 times the square root of output width divided by N). Gene biases have Gaussian mean 0 and SD 0.4, peak biases mean −2 and SD 0.5. Heads and raw counts are unavailable to planning. For each time t, let p be RNA means divided by the positive library size s (observed count total floored at one), and let h be peak probabilities. Dense and sparse use identical heads and s. RNA means must be finite and nonnegative with each sum within 1e-7 of s. Peak probabilities must be finite in [0,1].

The per-cell **assay error** is the square root of the time average of

`0.5 × sum_genes((sqrt(p) − sqrt(p*))²) + mean_peaks((h − h*)²)`.

Average each of the five per-cell scores arithmetically within each cohort. The pooled value is the mean of the 12 cohort means. The worst value is their maximum, separately for each measure. No rounding is used for comparisons. Reward is 1.0 exactly when all structural, interface and numeric requirements hold and every mean and maximum is at or below its respective ceiling. Otherwise it is 0.0.

| Measure | Pooled ceiling | Worst cohort ceiling |
|---|---:|---:|
| RNA response | 0.00408 | 0.00545 |
| ATAC response | 0.00412 | 0.00575 |
| RNA sensitivity | 0.00865 | 0.01230 |
| ATAC sensitivity | 0.00860 | 0.01195 |
| Assay error | 0.000860 | 0.001130 |
