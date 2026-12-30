# Paired profile cache

## Service boundary

Work in `/workspace`. Keep `Profile(backbone.GaussianDiffusion)` and `Cell(backbone.CrossAttentionBlock_cell)` in their supplied modules, with the inherited operators intact. Leave `backbone.py` byte-identical. Preserve `Profile.path` to absolute error ≤ 1e-12. For clean and noise vectors of length N and T step indices, it returns (T,N). It applies the supplied 1000-step Gaussian corruption to a clean embedding with one fixed Gaussian draw at the supplied step indices, then feature layer normalization with epsilon 1e-8. Python 3 imports your modules with the workspace on its search path. Local helpers and native code are allowed. Build binaries before submission.

Verification runs offline under torch.no_grad on two CPU cores with two concurrent workers, one Torch thread each. The entire verifier has 600 seconds. The memory limit is strictly below 2048 MiB, measured as Linux peak RSS of the parent plus twice the largest worker peak RSS. The container has 4096 MiB. Do not launch additional processes, use a GPU, inspect or interfere with verification, change inputs or model parameters, or share information across cells. Results for identical inputs and parameters must agree exactly across fresh instances. A fresh profile and block are used per cell.

## Technical calibration

The service receives one cell at a time. Before the paths exist it calls
`Profile.calibrate(history, monitors, sd)` exactly once on that cell. No later controls, other cells, biological features, noise draws, schedule or block are available at this point. This commitment is irrevocable. Each cell has its own independent control series. No state may pass between cells. There are also isolated method probes, so planning must work without a prior calibration call.

All real tensors in this contract are finite CPU torch.float64. Paired arrays place RNA first and ATAC second, each with 24 coordinates in the corresponding encoder space. Offsets are additive in the units of the unnormalized embeddings. A control residual is an instrument measurement minus its known reference, expressed in those units.

* `history` has shape (128,2,24). Rows run oldest to newest. Each row measures a different technical offset.
* `monitors` has shape (2,2,24). Its two replicates measure the **same** new offset affecting this cell.
* `sd` has shape (2,) and gives the ordinary monitor noise SD per assay.
* Return one tensor of shape (2,2,24). Slice 0 estimates the shared offset S on both assays. Slice 1 estimates the combined assay-specific offset P on both assays. Return offsets with their observed sign. Omitting this method means a zero estimate for both components.

### Measurement model

These are synthetic instrument challenges. Within one instrument setting, each offset is the sum of 5–7 latent mode vectors multiplied by fresh independent zero-mean Gaussian amplitudes of SD 0.52. The offset S uses 2–4 shared modes. Each shared mode has unit norm over all 48 coordinates, with 35–65% of squared norm in RNA and the rest in ATAC. The offset P uses 1–2 private modes per assay, each with unit norm on that assay and zero on the other. Within each assay, all nonzero directions are mutually orthogonal and randomly oriented. The number of modes is hidden. The directions change together once, after 32–80 historical rows inclusive. Counts of modes stay fixed. The monitors and incoming cell use the final setting.

Independent Gaussian measurement noise has mean zero and SD 0.006 for history or the indicated SD (0.016–0.029) for monitors. Independently, an entry can also receive a gross additive error drawn from a zero-mean Gaussian of SD 0.43. The unknown probability is 4.5–7.5% per monitor entry and eight percentage points higher for history. Neither type of readout error is added to the cell itself.

For a hidden paired biological embedding Z, the measured embedding is Z + S + P. The service subtracts both returned offsets from that measurement to obtain the sparse service's starting embedding. The dense reference starts at Z. The service constructs paths independently using the frozen corruption and normalization described above, with the same schedule and the same Gaussian draw in both versions of each modality. No rescaling or centering of the predicted offsets occurs before subtraction. Nonfinite paths fail.

## Planning

`Profile().plan(block, rna, atac, degree)` receives one paired cell. The two base paths have shape (T,N), with T=5 levels and N=24 latent features per modality. Both are available in full. They are generated after correction from separately embedded overdispersed RNA counts and binary chromatin peak calls with shared latent programs. Rows follow the same strictly decreasing schedule of zero-based indices in [0,999]. Each row is centered and has population variance at most one. Units are dimensionless. Equal feature indices across assays imply no correspondence. Inputs, weights and outputs are finite CPU torch.float64 tensors unless stated otherwise.

The block is a loaded `Cell().double().eval()`. In its inherited `_forward`, video is RNA and audio is ATAC. For a batch of B pairs, the inputs there have shape (B,1,N). The first two outputs are dense residual states, the next two are inputs and the last two are dense probability tables in (batch, query, key) order. The bias-free projections have width 64. Let cR be the dot product of flattened q_rna and k_atac weights divided by 8 and cA the reverse counterpart. Their magnitudes range from 0.15 to 0.45 inclusive. The dot products of trans_rna with v_atac and trans_atac with v_rna each have magnitude 0.8. Signs may differ independently. Use the live parameters.

Return W of shape (2,N,N) with both slices in **RNA row, ATAC column** order. Exactly N × degree pairs are retained, with integer degree=8. The slices must have identical positive supports. Absent weights are zero and present weights must be ≥ 1e-7. Every feature must have at least four incident pairs. Each row of W[0] and each column of W[1] sums to one within 1e-9 absolute error. The pair budget applies to the committed graph. Temporary planning storage is subject to the memory limit. The same W is used unchanged in both directions at every level and in every run. Any feasible tie choice is allowed.

## Execution

`block.sparse(rna, atac, W)` takes **current** states of shape (B,N) and returns a tuple (R,A,DR,DA), each of shape (B,N). The B rows are independent. Evaluate both directions simultaneously on these inputs. For RNA multiply each dense attention table elementwise by W[0] and normalize each query row to sum to one. For ATAC use W[1] transposed. Keep all value and output projections and residual additions unchanged. R and A are the resulting RNA and ATAC residual states.

DR[b,i] is the partial derivative of R[b,i] with respect to the current rna[b,i]. DA uses A and atac analogously. Include the residual identity. Hold W, the block and every other input fixed. The derivative is local to this call, excluding normalization, earlier updates and planning. Maximum absolute error against independent reconstruction across all four tensors must be ≤ 1e-8 on every call.

## Replay

For each modality m write X[m,t] for its supplied base row at t=0,…,4. The service runs three lanes in order, J (joint), F_R (RNA fixed) and F_A (ATAC fixed). For each lane l the input U[m,l,0] equals X[m,0]. At each t the service calls sparse with B=3, one row per lane. Write Y[m,l,t] for the returned state R or A and D for its local diagonal. Both outputs are evaluated and scored even for a fixed modality.

For t < 4, set U[m,l,t+1] to X[m,t+1] if m is fixed in l. Otherwise use elementwise

`U[m,l,t+1] = X[m,t+1] + 1.15 × tanh(Y[m,l,t] − X[m,t])`.

There is no further normalization. Current states can be noncentered and have variance above one. The service reconstructs sparse outputs from W for all feedback and scoring. A separate dense run (starred quantities) uses the original block with its own feedback. Its base rows are the hidden clean paths, including in the feedback subtraction and both fixed lanes. The sparse run uses its own corrected bases throughout.

## Interface checks

The same single-call rules also apply to centered planning probes (T,N,degree) of (2,8,3), (3,12,5) and (5,24,8), including ties and near-zero variance. For N=8 the minimum incidence is one. Execution probes use B in {1,2,3,5} and can include an independently supplied feasible W with N=12 and degree=4. The service checks changed live parameters including projection signs, exact reproducibility across instances and workers, batch permutations and single-row consistency (absolute tolerance 1e-12) and the local diagonals against central coordinate differences of the reference sparse states (step 1e-6, maximum absolute error ≤ 1e-7). These probes have no fidelity ceilings. Path probes include random, constant and zero vectors, lengths 8, 12 and 24 and schedules of 2–5 levels including endpoints. Step indices are CPU torch.int64. The public smoke uses a small random block for shape and dtype only.

## Fidelity

There are six equally weighted instrument regimes of 160 cells each. Each includes two biological panels of 80 cells each. The challenge covers balanced and asymmetric readout precision, shared-heavy and private-heavy drift and simultaneous stress. Panels vary count depth, chromatin accessibility, cell mixtures, coupling, signs and schedule. The regime and panel labels are hidden.

Define e=Y−Y* and d=D−D*. RMS is the square root of the arithmetic mean of squares over all indicated entries, concatenating arrays for multiple arguments. Compute six errors per cell. Hats denote estimated offsets. Response and sensitivity include all five levels, all three lanes and all features of both assays.

| Measure | Error |
|---|---|
| Shared drift | RMS(Ŝ − S) |
| Private drift | RMS(P̂ − P) |
| Response | RMS(e[R], e[A]) / 0.8 |
| Sensitivity | RMS(d[R] / abs(cR), d[A] / abs(cA)) / 0.8 |

**Conditional contrast** is the RMS over the two arrays below taken together, divided by 0.8. Include all features at t=3,4 only.

* e[R,F_A,t] − e[R,J,t]
* e[A,F_R,t] − e[A,J,t]

**Assay error** uses all six lane-level pairs at t=3,4. Each biological panel has fixed held-out linear diagnostic heads tied to the respective embedding matrices, followed by `Decoder.decode`. Each matrix has shape (output width,N), with 144 genes or 288 peaks. Independent standard Gaussian entries are normalized to unit column norm and scaled by 0.7 × sqrt(output width / N). Gaussian biases have mean 0 and SD 0.4 for genes, mean −2 and SD 0.5 for peaks. Heads and counts are unavailable to planning. Dense and sparse use identical heads and library size s (observed count total floored at one). RNA means are s times softmax of gene logits and must be finite, nonnegative and sum to s within 1e-7. Peak probabilities h are sigmoid of peak logits and must be finite in [0,1]. Let p be RNA means divided by s. The error is the square root of the six-pair arithmetic mean of

`0.5 × sum_genes((sqrt(p) − sqrt(p*))²) + mean_peaks((h − h*)²)`.

Average each per-cell error arithmetically within each regime. Pooled is the arithmetic mean of the six regime means. Worst is their maximum separately for each measure. Reward is 1.0 exactly when all requirements hold and every pooled and worst value is ≤ its ceiling without rounding. Otherwise it is 0.0.

| Measure | Pooled ceiling | Worst regime ceiling |
|---|---:|---:|
| Shared drift | 0.00486 | 0.00655 |
| Private drift | 0.00542 | 0.0074 |
| Response | 0.0126 | 0.0146 |
| Sensitivity | 0.0376 | 0.0425 |
| Conditional contrast | 0.01645 | 0.0185 |
| Assay error | 0.00338 | 0.00395 |
