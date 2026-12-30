# Causal transfer with delayed chamber measurements

## Submission and time order

Implement `transfer.infer(case)` and `edges.contributions(net, query)` below the respective `# EDIT BELOW` lines. Preserve each complete prefix including the marker. Helpers may be defined below those lines. Only these two workspace modules are imported by the isolated Python 3 worker. A separate program is never invoked. Use deterministic CPU calculations with the standard library, NumPy, SciPy and PyTorch. No network, GPU, subprocesses, file I/O, runner introspection, changes to supplied functions or shared target data. Data-independent caches are allowed. The worker persists with one PyTorch thread. The worker has two CPUs. Its main routine including imports of submission modules, data generation, all checks and scoring must complete within 580 seconds. The outer timeout is 600 seconds. Peak process RSS including the evaluator must be ≤ 3072 MiB.

A stream follows one target gene (TG) for six releases numbered 0 through 5. The incoming cell context is 0 on even releases and 1 on odd releases. The worker supplies one release at a time. Each call sees the current packet and a mutable Python dictionary `case['state']`, initially empty, retained by identity only for this stream. Only the contents of that dictionary may be changed. Treat all other inputs, including the network, as read-only. Do not retain data across streams. The estimate and its edge allocations are committed and scored before the next packet is supplied. No revisions, feedback, access to future samples or advance knowledge of future calibration values. Streams can end early in interface checks. Independent streams may be interleaved.

## Data

All indices start at zero. Inputs are finite NumPy float64 arrays unless indicated. There are d = t+r features, first t = floor(d/2) transcription factor (TF) log RNA values, then r regulatory element (RE) log accessibility values selected within 1 Mb of the TG transcription start site. Profiles are standardized pseudo-bulk values including measured zeros. Target response is in normalized expression units and can be negative. There are no extra intercepts or padding. The domain is 4 ≤ d ≤ 11, 1 ≤ k ≤ 4, 2 ≤ n ≤ 10 triplets per release.

| Fixed field | Shape or type | Meaning |
|---|---|---|
| w, b | (64,d), (64,) | Atlas first affine layer |
| v, c | (16,64), (16,) | Second affine layer |
| u, h | (1,16), (1,) | Scalar output affine layer |
| direction | (64,d) | Calibrated first-layer displacement, nonzero in one to eight hidden rows |
| precision | (64,d) | Positive diagonal retention weights |
| motif | (r,t) | Nonnegative RE by TF affinities. Isolated nodes allowed |
| smooth | Python float | Nonnegative graph coefficient |
| k | scalar integer array | Number of shifted columns per pure program |
| load, scatter | (t,r), (r,) | Conditional accessibility slopes and positive residual standard deviations |

| Release field | Shape or type | Meaning |
|---|---|---|
| epoch, source | Python ints | Release number and incoming context |
| state | dict | Private per-stream storage as above |
| tf, re | (n,3,t), (n,3,r) | RNA and accessibility triplets in recorded order |
| y | (n,3) | Observed TG readout in RNA order |
| retain | (n,2) | Retention fractions for the two stages in exposure state 0 |
| start, bridge, move | (6,), (6,6), (n−1,6,6) | Initial, between-release and within-release registration probabilities |
| keep, shift | (n,), (n,3) | Sign persistence probabilities and calibrated offsets in RNA order |
| cov, burst | (n,3,3), scalar float array | Positive definite ordinary RNA-order error covariances and probability of damage |
| programs | (3,d,d) | Signed reassignments for the returning context |
| bias, drive | (3,3), (3,t,r) | Exposure transition logits and binding sensitivities |
| alternate | (2,n,2) | Retention fractions for exposure states 1 and 2 in that order |
| tap_shift | (n,3) | Upstream offset in RNA order at acquisition |
| scale, rho | (n,), (n,) | Positive upstream noise scale and signed correlation strictly between −1 and 1, both at acquisition |
| echo | (n,3) | Upstream records arriving now in their original RNA order |
| query | (4,d) | Already paired profiles in panel order |

## Observation law

The supplied `transfer.model(case,z)` defines f_z. Its first weight matrix is w + direction times z columnwise, with both rectified hidden layers and all remaining parameters fixed. The initial program of each context is drawn independently. Each is a vector with exactly k nonzero entries, each ±1. Its probability among these vectors is proportional to exp(−0.5 times `transfer.penalty(case,z)`). For D = direction times z columnwise, the penalty is the sum of precision times D² over entries plus smooth times trace(D L Dᵀ). L is the supplied normalized graph of the symmetric TF–RE adjacency with upper right block motifᵀ and zero diagonal blocks. Each side of the combinatorial Laplacian is scaled by the diagonal of (degree + 1e−12)^(−1/2). Isolated nodes contribute zero. The contexts may overlap or coincide.

### Exposure and program history

Let Z[e] be the pure program entering on release e. Releases 0 and 1 use the respective initial draws. Their exposure states m[0] and m[1] are both 0. Ignore programs, drive, bias and alternate on those releases. At each e ≥ 2, the returning context still has program z = Z[e−2] immediately before exposure. Let B(z) be its t by r binding matrix. For W = w + D, normalize each column by its Euclidean norm plus 1e−6 times the mean column norm. B is the matrix of inner products of normalized TF columns with normalized RE columns, as in `edges.network`. Mean column norm is positive throughout the admissible domain.

The exposure state m[e] is drawn once for the whole release. For j in {0,1,2} its conditional probability is exp(l[j]) divided by the sum of exp(l) over the three states, where

    l[j] = bias[m[e−1],j] + sum over a,b of drive[j,a,b] B(z)[a,b].
    Z[e] = programs[m[e]] @ z.

The previous exposure is from the immediately preceding release across contexts. Each programs matrix has one ±1 per row and column and zeros elsewhere. TF and RE blocks stay separate. State 0 has the identity matrix. Different states can give identical programs. This synthetic calibration represents redistribution and reversal of regulatory effects. Only new material changes. An older cohort i continues to carry Z[i] even after another exposure of its context. The initial penalty applies only to the initial draws.

### Profiles and registration

For each paired profile before scrambling, given the TF row x, RE component j is Gaussian with mean (x @ load)[j] and standard deviation scatter[j], independently across components and rows. Independent dropout then replaces each component with exact zero with a common probability within a panel, independent of slot and value. These zeros are inputs to f. TF rows may have correlated columns. The TF distribution and dropout rate vary by panel and convey no information about transfers, registration or instrument state given calibration. Four paired queries and twenty unseen paired probes per release come from a separate evaluation panel with the same conditional law. Their responses are withheld.

Every triplet has a registration index in 0…5 with RNA-slot to recorded RE-slot maps (012), (021), (102), (120), (201), (210) respectively, written as lists of images. For example (120) pairs RNA slot 0 to RE slot 1. No exchange crosses triplets. The index is independent of the original paired profiles. Draw the very first index from start. Each later index follows the row of the transition matrix indexed by the preceding index, with columns giving the new index. Use bridge for triplet 0 of each subsequent release and move[g−1] for triplet g ≥ 1. Ignore bridge at epoch 0 and start after epoch 0. Transitions may contain zeros.

The instrument polarity S is ±1. It is drawn uniformly at the first triplet and redrawn independently and uniformly whenever the registration index changes, including across releases. When the index stays the same, S keeps its preceding sign with probability keep[g] and flips otherwise. The sign applies to all three slots. Probability fields and retention fractions lie in [0,1].

### Transport and paired readout

The two stages contain fractions H and O over the six release cohorts in order. Initially H = O = (1,0,0,0,0,0). At triplet g of release e, take (a,b) from retain[g] for m[e] = 0 or alternate[m[e]−1,g] otherwise. With unit vector u_e at e, update in acquisition order across all release boundaries

    H ← a H + (1−a) u_e
    O ← b O + (1−b) H

Use the updated H on the second line. Both populations are nonnegative with total mass one. For each slot, X concatenates the TF row and the paired RE row. F[i] is the three-vector of f evaluated with Z[i] on this triplet's three X rows. Both stages use the same current profiles for all i ≤ e. Mixing is linear in normalized response units. Features and weights remain specific to the profile and program respectively.

At this triplet draw a shared damage multiplier q, equal to 16 with probability burst and 1 otherwise. Given q draw two independent three-vectors U,V from the centered Gaussian with covariance q cov[g]. The outlet measurement y and the upstream measurement A are

    y[g] = sum_i O[i] F[i] + S shift[g] + U
    A    = sum_i H[i] F[i] + S tap_shift[g]
           + scale[g] (rho[g] U + sqrt(1−rho[g]²) V).

The sums include i = 0 through e. A is recorded at the same acquisition as y[g]. Index all triplets across the stream consecutively starting at 0. At global index j, echo[g] is the original A from j−2, or an all-zero placeholder for j < 2. The delay crosses releases and preserves the original slot order. All parameters and latent states in A refer to its original acquisition. There is no final flush. The commitment follows the last arrival of this release. Damage and Gaussian innovations are independent across triplets. Conditional on the supplied calibrations, draws are independent except for the dependencies above. Future calibrations are unavailable.

## Outputs and hard checks

* Return a real NumPy vector z of shape (d,) from `infer` for the pure incoming Z[epoch] at this release. Fractional coordinates are allowed. Each absolute coordinate must be ≤ 1 + 1e−8, and the sum of absolute coordinates ≤ k + 1e−8.
* `contributions` receives a double-precision CPU network in evaluation mode under no-grad and a query array. Return a real NumPy array of shape (4,d) in query and feature order. Each entry must agree to absolute error ≤ 2e−6 with the signed allocation for **that network**. The evaluator calls this function on each committed network and independently on ReLU networks of the same architecture, including zero and single-feature profiles.
* For query x and column j the signed allocation is the uniform average over all d! feature orders of the change in scalar response when j joins the preceding columns. Present columns take their values from x and absent columns are zero. Change means after minus before including all biases. All columns participate even for zero-valued entries. On all checks each row sum must equal f(x)−f(0) within absolute error 2e−5.
* Repeating identical stream prefixes from fresh state must reproduce estimates within absolute error 1e−12 even across intervening targets. Ignore fields specified as unused within that same tolerance. The supplied model and binding functions must retain their original outputs (absolute differences below 1e−12 on first-layer weights and binding, below 1e−10 on the penalty). Interface checks may exercise the stated shape and parameter boundaries with arbitrary finite observations. The worker converts outputs to float64. Invalid shapes, complex or nonfinite outputs, exceptions, timeout or any failed check give zero reward.

## Scoring

For any adjustment z define five readouts in this order. The supplied `edges.network` fixes the binding normalization including its stabilizer. A is the independently evaluated full-precision four-row signed allocation at z.

1. Transfer is z itself.
2. Binding is the t by r TF–RE slice from `network`.
3. TF edges are the TF columns of A followed vertically by twice their columnwise mean absolute value as a fifth row.
4. RE edges are the corresponding five rows for RE columns.
5. Expression is f_z on the twenty unseen profiles, without noise, polarity offset or carryover.

For each release and readout, E is the sum of squared elementwise differences between the estimate's readout and that of Z[epoch]. B replaces the estimate with the zero transfer in that calculation. Define stabilizers a = (1, 0.05, 0.16, 0.16, 0.5) in squared readout units. Each term before weighting lies in [0,1). This bounds the influence of an extreme error on a single profile panel. The denominator evaluates the same term with the zero transfer as the estimate. Later commitments receive greater weight as the stream accumulates evidence. For each of four regimes of 1,280 streams, sum over all targets and releases separately for each readout

    loss = sqrt( sum[(epoch+1) E/(B+a+E)] / sum[(epoch+1) B/(2B+a)] ).

Denominators are positive. The frozen atlas scores one on each axis. Pooled loss is the arithmetic mean of the four regime losses in each column. Regime numbers are for reporting only and never supplied. No intermediate rounding. Reward is one exactly when every hard check passes and each loss is at or below its corresponding limit, including all pooled and all individual limits. Otherwise reward is zero.

| Scope | Transfer | Binding | TF | RE | Expression |
|---|---:|---:|---:|---:|---:|
| Regime 1 | 0.516 | 0.547 | 0.482 | 0.500 | 0.500 |
| Regime 2 | 0.512 | 0.538 | 0.461 | 0.505 | 0.498 |
| Regime 3 | 0.382 | 0.411 | 0.359 | 0.353 | 0.366 |
| Regime 4 | 0.390 | 0.418 | 0.378 | 0.389 | 0.393 |
| Pooled | 0.440 | 0.468 | 0.410 | 0.427 | 0.429 |
