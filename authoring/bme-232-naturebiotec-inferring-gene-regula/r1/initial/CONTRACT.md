# Causal two-context atlas transfer

## Submission and time order

Implement `transfer.infer(case)` and `edges.contributions(net, query)` below the respective `# EDIT BELOW` lines. Preserve each complete prefix including the marker. Helpers may be defined below those lines. Only these two workspace modules are imported by the isolated Python 3 worker. A separate program is never invoked. Use deterministic CPU calculations with the standard library, NumPy, SciPy and PyTorch. No network, GPU, subprocesses, file I/O, runner introspection, changes to supplied functions or shared target data. Data-independent caches are allowed. The worker persists with one PyTorch thread. The entire check has 600 seconds, two CPUs and a peak process RSS limit of 3072 MiB including the evaluator.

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
| k | scalar integer array | Number of shifted columns per true context |
| load, scatter | (t,r), (r,) | Conditional accessibility slopes and positive residual standard deviations |

| Release field | Shape or type | Meaning |
|---|---|---|
| epoch, source | Python ints | Release number and incoming context |
| state | dict | Private per-stream storage as above |
| tf, re | (n,3,t), (n,3,r) | RNA and accessibility triplets in recorded order |
| y | (n,3) | Observed TG readout in RNA order |
| retain | (n,2) | Fractions retained by two successive stages |
| start, bridge, move | (6,), (6,6), (n−1,6,6) | Initial, between-release and within-release registration probabilities |
| keep, shift | (n,), (n,3) | Sign persistence probabilities and calibrated offsets in RNA order |
| cov, burst | (n,3,3), scalar float array | Positive definite ordinary RNA-order error covariances and probability of damage |
| query | (4,d) | Already paired profiles in panel order |

## Observation law

The supplied `transfer.model(case,z)` defines f_z. Its first weight matrix is w + direction times z columnwise, with both rectified hidden layers and all remaining parameters fixed. For each stream draw two independent transfers z₀ and z₁, constant for the respective contexts. Each has exactly k nonzero entries, each ±1. Conditional on the atlas and calibration, its probability among these vectors is proportional to exp(−0.5 times `transfer.penalty(case,z)`). The frozen penalty defines diagonal retention, normalized motif graph energy and zero-degree handling. The contexts may overlap or coincide.

For each paired profile before scrambling, given the TF row x, RE component j is Gaussian with mean (x @ load)[j] and standard deviation scatter[j], independently across components and rows. Independent dropout then replaces each component with exact zero with a common probability within a panel, independent of slot and value. These zeros are inputs to f. TF rows may have correlated columns. The TF distribution and dropout rate vary by panel and convey no information about transfers, registration or instrument state given calibration. Four paired queries and twenty unseen paired probes per release come from a separate evaluation panel with the same conditional law. Their responses are withheld.

Every triplet has a registration index in 0…5 with RNA-slot to recorded RE-slot maps (012), (021), (102), (120), (201), (210) respectively, written as lists of images. For example (120) pairs RNA slot 0 to RE slot 1. No exchange crosses triplets. The index is independent of the original paired profiles. Draw the very first index from start. Each later index follows the row of the transition matrix indexed by the preceding index, with columns giving the new index. Use bridge for triplet 0 of each subsequent release and move[g−1] for triplet g ≥ 1. Ignore bridge at epoch 0 and start after epoch 0. Transitions may contain zeros.

The instrument polarity S is ±1. It is drawn uniformly at the first triplet and redrawn independently and uniformly whenever the registration index changes, including across releases. When the index stays the same, S keeps its preceding sign with probability keep[g] and flips otherwise. The sign applies to all three slots. Probability fields and retention fractions lie in [0,1].

In this synthetic assay, the calibrated target channel combines the two contexts on a **common matched input profile**. Only the target readout has carryover. The fractions of context 1 in the first stage and outlet are initially H = O = 0. Process triplets in acquisition order without resetting at releases. For (a,b) = retain[g] update in this order

    H ← a H + (1−a) source
    O ← b O + (1−b) H

Each stage has total fraction one, with context 0 accounting for the remainder. For each RNA slot i let X be its TF row followed by its paired RE row. For the updated outlet and current polarity the observation is

    y[g,i] = (1−O) f_z₀(X) + O f_z₁(X) + S shift[g,i] + error[g,i].

This linear mixture is defined in normalized readout units. It does not mix feature vectors or weights. The three errors together are centered Gaussian with covariance cov[g] with probability 1−burst and 16 cov[g] otherwise. Damage is shared across slots. Damage draws and Gaussian innovations are independent across triplets and independent of profiles, instrument states and transfers. Other draws are independent except for the dependencies specified above.

## Outputs and hard checks

* Return a real NumPy vector z of shape (d,) from `infer` for the pure incoming context at this release. Fractional coordinates are allowed. Each absolute coordinate must be ≤ 1 + 1e−8, and the sum of absolute coordinates ≤ k + 1e−8.
* `contributions` receives a double-precision CPU network in evaluation mode under no-grad and a query array. Return a real NumPy array of shape (4,d) in query and feature order. Each entry must agree to absolute error ≤ 2e−6 with the signed allocation for **that network**. The evaluator also calls this function independently on networks of the same architecture, including zero and single-feature profiles.
* For query x and column j the signed allocation is the uniform average over all d! feature orders of the change in scalar response when j joins the preceding columns. Present columns take their values from x and absent columns are zero. Change means after minus before including all biases. All columns participate even for zero-valued entries. On independent checks each row sum must equal f(x)−f(0) within absolute error 2e−5.
* Repeating identical stream prefixes from fresh state must reproduce estimates within absolute error 1e−12 even across intervening targets. The supplied model and binding functions must retain their original outputs (absolute differences below 1e−12 on first-layer weights and binding, below 1e−10 on the penalty). The worker converts outputs to float64. Invalid shapes, complex or nonfinite outputs, exceptions, timeout or any failed check give zero reward.

## Scoring

For any adjustment z define five readouts in this order. The supplied `edges.network` fixes the binding normalization including its stabilizer. A is the independently evaluated full-precision four-row signed allocation at z.

1. Transfer is z itself.
2. Binding is the t by r TF–RE slice from `network`.
3. TF edges are the TF columns of A followed vertically by twice their columnwise mean absolute value as a fifth row.
4. RE edges are the corresponding five rows for RE columns.
5. Expression is f_z on the twenty unseen profiles, without noise, polarity offset or carryover.

For each release and readout, E is the sum of squared elementwise differences between the estimate's readout and that of z_source. B replaces the estimate with the zero transfer in that calculation. Define stabilizers a = (1, 0.05, 0.16, 0.16, 0.5) in squared readout units. Later commitments receive greater weight as the stream accumulates evidence. For each of four regimes of 896 streams, sum over all targets and releases separately for each readout

    loss = sqrt( sum[(epoch+1) E/(B+a)] / sum[(epoch+1) B/(B+a)] ).

Denominators are positive. The frozen atlas scores one on each axis. Pooled loss is the arithmetic mean of the four regime losses in each column. Regime numbers are for reporting only and never supplied. No intermediate rounding. Reward is one exactly when every hard check passes and each loss is at or below its corresponding limit, including all pooled and all individual limits. Otherwise reward is zero.

| Scope | Transfer | Binding | TF | RE | Expression |
|---|---:|---:|---:|---:|---:|
| Regime 1 | 0.568 | 0.621 | 0.556 | 0.581 | 0.515 |
| Regime 2 | 0.431 | 0.474 | 0.415 | 0.423 | 0.371 |
| Regime 3 | 0.497 | 0.545 | 0.468 | 0.497 | 0.445 |
| Regime 4 | 0.353 | 0.377 | 0.329 | 0.345 | 0.315 |
| Pooled | 0.454 | 0.495 | 0.434 | 0.453 | 0.404 |
