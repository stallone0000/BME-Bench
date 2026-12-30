# Local atlas transfer and edge audit

## Submission

Implement `transfer.infer(case)` and `edges.contributions(net, query)` below the respective `# EDIT BELOW` lines. Preserve the complete prefix including the marker in each file. Helpers may be defined below those lines. Only these two modules are imported from the workspace by the isolated Python 3 worker. A separate program is never invoked. No network, GPU, subprocesses, file I/O, introspection of the runner, changing supplied functions or state shared between targets other than data-independent caches. Treat arguments as read-only. Use deterministic CPU calculations. Standard library, NumPy, SciPy and PyTorch are available. The worker persists, handles one target at a time, and uses a single PyTorch thread. The entire check has 600 seconds and two CPUs. Stay below 3 GiB total including the evaluator.

## Atlas and assay

Each case concerns one target gene (TG). Inputs are finite NumPy float64 arrays unless specified. All indices start at zero. Rows are samples. Columns 0 through t−1 are transcription factor (TF) log RNA levels. The remaining r columns are regulatory element (RE) log accessibility, already selected within 1 Mb of the TG transcription start site. No genomic reordering or boundary selection remains. All profiles are standardized pseudo-bulk values, dimensionless, including measured zeros after transformation. Use them as supplied. There are no missing entries, time lags, padding or extra intercept columns. Target response is in the atlas's normalized expression units and may be negative.

| Field | Shape or type | Meaning |
|---|---|---|
| w, b | (64,d), (64,) | Atlas first affine layer, d = t+r |
| v, c | (16,64), (16,) | Second affine layer |
| u, h | (1,16), (1,) | Output affine layer |
| direction | (64,d) | Calibrated first-layer change at unit amplitude, nonzero in at most eight hidden rows |
| precision | (64,d) | Positive diagonal retention weights in first-layer coordinates |
| motif | (r,t) | Nonnegative motif affinities, RE rows by TF columns. Isolated nodes allowed |
| smooth | Python float | Nonnegative graph penalty coefficient |
| k | scalar integer array | Number of shifted columns in the true target |
| tf, re | (n,3,t), (n,3,r) | RNA and accessibility triplets in recorded order |
| y | (n,3) | Noisy TG expression in RNA order |
| cov | (n,3,3) | Positive definite error covariance in RNA order for ordinary triplets |
| burst | scalar float array | Probability of a damaged triplet |
| start, move | (6,), (n−1,6,6) | Registration probabilities |
| query | (4,d) | Four already paired profiles in panel order |

Domain including the smoke case is 4 ≤ d ≤ 11, t = floor(d/2), 1 ≤ k ≤ 4, 2 ≤ n ≤ 10. No linkage of genes or ordering across calls is implied.

For a transfer vector z, the supplied `transfer.model(case,z)` defines the scalar response f_z. It adds direction times z columnwise to w and keeps all other parameters fixed. Both hidden activations are rectified linear. The latent z* is ternary (−1, 0, +1), with exactly k nonzeros. Conditional on the atlas and calibration fields, each such vector has probability proportional to exp(−0.5 times `transfer.penalty(case,z*)`). The frozen penalty defines the exact graph convention and treatment of zero degree. A case has one z* for all triplets, queries and evaluation probes.

Triplets come from paired, correlated profiles, with varying accessibility dropout and motif structure. The following registration law describes the recording process **before** observing the scrambled profiles. Independently of the paired data, each triplet has a hidden state in 0…5. The corresponding RNA-slot to recorded RE-slot maps are (012), (021), (102), (120), (201), (210) in that order, written as lists of images. For example (120) pairs RNA slot 0 with RE slot 1. The initial state has probabilities start. Entry move[g,i,j] gives the probability of j in triplet g+1 given i in triplet g. There is no wraparound or terminal condition. No exchange crosses a triplet. The entire recorded panel is available at inference.

For each RNA slot, the noise-free target is f_z* on that slot's TFs followed by its paired REs. Add a centered trivariate Gaussian in RNA order per triplet g. Its covariance is cov[g] with probability 1−burst and 16 times cov[g] otherwise. Damage is shared by all three slots. Damage draws and error vectors are independent between triplets and independent of registration and inputs. The four queries and twenty hidden expression probes are clean paired profiles from a separate panel. Their target values are never supplied.

## Required outputs and hard checks

* `infer` returns a real NumPy vector of shape (d,). Fractional estimates are allowed. Each absolute coordinate must be at most 1 + 1e−8 and the sum of absolute coordinates at most k + 1e−8. No rounding or discrete support recovery is required.
* `contributions` receives the double-precision CPU network built with that estimate, in evaluation mode under no-grad, and the query array. Return a real NumPy array of shape (4,d) in query and feature order. Every entry must agree to absolute error ≤ 2e−6 with the following signed allocation **for the returned model**.
* For query x and column j, the allocation is the uniform average over all d! feature orders of the change in scalar response when j joins the columns preceding it. Present columns take their values from x, every absent column is zero. Change means after minus before, with both layers active and all biases retained. All columns participate even for zero-valued entries. There are no rank ties or stochastic backgrounds. Thus each row sums to the change from the all-zero profile.
* Any failed hard check, invalid shape, nonfinite output, exception or timeout fails the task. The worker converts outputs to float64. The evaluator independently computes the audited allocations at full precision for scoring.

## Losses and pass rule

For any transfer z, define five readouts R in the following order. The supplied `edges.network` fixes the binding normalization including the stabilizer. Let A denote the exact four-row signed allocation at z.

1. Transfer is z itself.
2. Binding is the t by r TF–RE slice returned by `network` for this model.
3. TF edges are the TF columns of A followed vertically by one row equal to twice their columnwise mean absolute value.
4. RE edges are the corresponding five rows for RE columns. The extra row gives population strength equal weight to four individual profiles under squared error.
5. Expression is f_z on all twenty hidden profiles, without measurement noise.

For each gene and readout let E be the sum of squared elementwise differences between R at the estimate and at z*. Let B be the same quantity replacing the estimate by the zero vector. In readout order define a = (1, 0.05, 0.06, 0.06, 0.5) in squared readout units. For each of twelve regimes of 128 genes, the loss for that readout is

    sum_genes[E/(B+a)] / sum_genes[B/(B+a)].

All denominators are positive. This weighting limits domination by large shifts. Pooled loss is the arithmetic mean of the twelve losses, separately per column. No intermediate rounding. Reward is one only if every hard check passes, every pooled loss is at or below its pooled cap and **each** regime is at or below every individual cap. Otherwise reward is zero.

| Scope | Transfer | Binding | TF | RE | Expression |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.480 | 0.498 | 0.427 | 0.438 | 0.389 |
| Individual regimes 3, 6 and 7 | 0.680 | 0.720 | 0.654 | 0.699 | 0.571 |
| Each of the other nine regimes | 0.580 | 0.600 | 0.654 | 0.699 | 0.571 |

Regimes are numbered 1 through 12 for reporting only. The regime is never an input to the estimator. The wider limits on latent transfer and binding apply to a higher-ambiguity group. All genes use the same output checks.
