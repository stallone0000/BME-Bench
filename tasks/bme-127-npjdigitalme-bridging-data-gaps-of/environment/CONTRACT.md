# Four-epoch clinical replay

An ICU service adapts a recurrent mortality model to a rare target condition. The target stays are already retained. This audit covers the source side of the service. At compression time the entire source bank and initial checkpoint are available. The service discards the unselected stays before the first epoch. One replay plan must preserve the history of four types of updates as a full-bank training run changes the model and rotates source priorities. No patient-level prediction accuracy is scored.

## Entry points

Work in the two existing Python modules. Keep the exact class names, direct bases and method signatures including parameter names and static methods. You may add helper modules under the workspace. Leave the supplied backbone, decoder, discriminator, graph, sampler, dataset/snapshot.py, seed utilities, package initializers and configuration intact. The verifier checks their file digests. It imports the extensions directly in a fresh Python interpreter for the suite. No executable entry point or saved files are consumed.

All methods must be deterministic, without cross-case state, external data, network access, changes to supplied model state, input mutation or interaction with the grader. Use CPU double precision. The worker uses one numerical library thread, deterministic Torch operations and initial Torch and NumPy seeds of zero. Standard output is reserved for the harness. The verifier has two CPU cores and 600 seconds overall. Its single suite worker has 565 seconds of wall time including imports and reference work. The worker process group has a 3 GiB summed RSS ceiling sampled every 100 ms. There are 12 independent cases. Any violation, exception or invalid output fails the suite with reward 0.0. All checks passing earns 1.0.

### Source identity

`dataset.replay.ReplaySampler.sources(embedding, target, count)` is static. The input is a finite NumPy float64 matrix of nonzero condition vectors, an integer target row and an integer source count K. Vectors summarize diagnosis co-occurrence, physiological record distributions and shared medication. Return a NumPy integer vector of K distinct source row indices. Their cosine similarity to the target must be the K highest among all other rows, in descending order. Compare the exact real values represented by the input floats. Exact ties favor the lower original zero-based row index. This result is checked separately.

The supplied training tensors cover those K sources only. Domain 0 denotes the retained target in the classifier. Source labels 1 through K follow the required order, independent of the order of admissions. No target data need to be reconstructed. Cases may have 3–64 condition rows, embedding width 2–32 and 2–16 sources, strictly fewer than the number of rows. Each source has 8–48 distinct stays with mortality fraction in [0.15, 0.45], at least two events and at least four survivors. Rows need not be contiguous by source.

### Admission responses

`models.replay.ReplayEncoder.responses(self, decoder, critic, demo, x, y, domain)` receives the current network state. The encoder is the supplied recurrent model with one binary logit, three context inputs, six time channels and hidden width 10. The next-hour decoder accepts 20 fused coordinates and predicts six channels. The conditional discriminator has input width 20, one prediction input, hidden width 12 and K+1 domain logits. All are in evaluation mode with gradients available. Calls use the supplied weights. Each stay begins with the model's default initial state.

| CPU tensor | Shape | Meaning |
|---|---|---|
| demo | N × 3 | (age in years − 60)/18 and two binary context indicators |
| x | N × 24 × 6 | First ICU day in increasing one-hour bins, already filled and standardized |
| y | N | Observed ICU mortality, 1 for death, 0 for survival |
| domain | N | Source labels as int64 |

All floating-point inputs are float64. Physical units, centers and divisors for x are listed below. A standardized value of zero means the center. Missing measurements were filled within stay, with a fixed training center as fallback. Bin h spans [h, h+1) hours since admission. Use the delivered values without further imputation, padding or interpolation. Each prefix starts at bin 0 with zero hidden and cell states. There is no transition beyond bin 23.

| Channel in order | Unit | Center | Divisor |
|---|---|---:|---:|
| Heart rate | beats/min | 90 | 16 |
| Mean arterial pressure | mmHg | 80 | 14 |
| Peripheral oxygen saturation | % | 95 | 4 |
| Respiratory rate | breaths/min | 20 | 5 |
| Temperature | °C | 37.2 | 0.85 |
| Creatinine | mg/dL | 1.6 | 1 |

Return four finite NumPy float64 matrices in the order below. Each row concerns one stay only, in input order. Derivatives are evaluated at the unmodified checkpoint, without averaging over admissions or weighting by condition. Use natural logarithms, standard PyTorch activation derivatives, and ordinary unweighted losses. All time indices below start at zero. Concatenation is in the listed order with the channel or parameter index varying fastest.

1. **Forecast** (N × 18). For each prefix ending at t, the decoder input is the encoder's fused embedding for bins 0 through t inclusive. The forecast target is x at t+1. For each of the three sets of end indices 0–7, 8–15 and 16–22, report the gradient with respect to the decoder's six final linear biases of the mean squared error over all channels and all end indices in that set. Report the three gradients consecutively.
2. **Mortality** (N × 22). At prefix lengths 12 and 24, the loss is binary cross entropy of the raw mortality logit with y (BCE with logits). For each length report the gradient with respect to the predictor's last linear weight row in native order, followed by its bias derivative.
3. **Calibration** (N × 18). Define D as multiclass cross entropy for the true source label using the critic's raw logits. Its arguments are the full-day fused embedding and the raw mortality logit, both from the same full-day input. For each of the three time windows 0–7, 8–15 and 16–23, consider six independent additive offsets in standardized units, each applied to one channel throughout that window. Report the derivatives of **−D** at zero offset. Both input paths into the critic vary with the offsets. The context remains fixed.
4. **Domain** (N × 12). For the same full-day example report the derivatives of **+D** with respect to the first linear bias vector in `critic.predictor`, in native order.

Every entry must agree with the independent audit to absolute error at most `2e-9 + 2e-8 * abs(reference)`. The verifier checks this interface at epoch zero. Return a tuple or list. It checks that all supplied modules remain in evaluation mode, with unchanged state, trainable parameters and empty parameter gradients. This also applies after compression.

### Replay plan

`dataset.replay.ReplaySampler.compress(blocks, domain, y)` is static and called once. The last two arguments are NumPy views of the corresponding tensors. The first is a `dataset.snapshot.ReplayBank`, a tuple containing the four returned epoch-zero matrices in order. Its additional attributes are read-only inputs.

* `blocks.models` contains the supplied ReplayEncoder, decoder and critic in that order at epoch zero.
* `blocks.demo` and `blocks.x` are the same CPU tensors as in the response call.

Return a finite nonnegative NumPy float64 array W of shape (4, N). A constant plan of shape (N,) is also accepted and repeated across all four epochs. W[t,i] is the conditional probability within the source of admission i at epoch t. The service applies the external source priority separately.

The positive support must be identical for all four rows. For each source exactly one death and three survivors must have strictly positive weights. All other entries must be zero. Each positive weight must be in [0.055, 0.50] inclusive with absolute boundary tolerance 1e-9. For each epoch, each source and each outcome separately, the weights must sum to the observed fraction of that outcome within the source to absolute error at most 1e-8. No synthetic stays or substitutions are allowed. Any plan satisfying all gates is accepted, with no tie break between plans.

## Reference training trajectory

Time t in this section denotes an epoch, from 0 through 3. The source priority a[t,j] depends on the one-based source label j.

    a[0,j] = 1
    a[t,j] = 0.35 + 1.30 * (floor((j-1) / 2^(t-1)) mod 2)   for t = 1,2,3

Let j(i) denote the source of i, n_j its source size, and u_i = 1/n_j(i). In each epoch the full-bank training weight q_i is a[t,j(i)] u_i divided by the sum of a[t,j] over all K sources. There are no target examples in these updates. The target domain class is present in the domain softmax.

At the **start** of each epoch, the four matrices B[t] are defined by the admission response formulas above at that epoch's checkpoint. These reference values are independent of W and of the submitted responses. For each of epochs 0, 1 and 2, the next checkpoint results from the following ordered full-batch updates on the original data, in evaluation mode with gradients. All states carry forward, including both optimizers' moments and step counters.

1. The critic takes one Adam step, learning rate 0.013, on all its parameters to minimize the q-weighted sum of full-day D. The encoder is fixed.
2. With the **updated** critic fixed, the encoder and decoder take one joint Adam step, learning rate 0.009, on all their parameters. The loss is the q-weighted sum of each stay's full-day BCE with logits plus 0.6 times its forecast MSE minus 0.4 times its full-day D. Both paths to the critic vary. Here forecast MSE is the mean over all 23 next-hour transitions and six channels, with each scalar weighted equally.

Each optimizer starts at zero moments. Each step uses only the current loss gradient g. With step number h starting at 1, learning rate r and elementwise operations, Adam is

    m = 0.9 m + 0.1 g
    v = 0.999 v + 0.001 g²
    parameter -= r (m / (1 - 0.9^h)) / (sqrt(v / (1 - 0.999^h)) + 1e-8).

There is no weight decay, clipping, AMSGrad or learning rate schedule. The reference uses CPU float64 PyTorch Adam. There is no update after the final measurement.

## Scoring the replay history

For each block independently, exposure-adjusted rows at epoch t are R_i = a[t,j(i)] B[t]_i. For a source-outcome stratum s let n_s be its size, p_s = n_s/n_j its fraction within source j, and b_s = 1 for deaths or 3 for survivors. Let V_s be the sum of the coordinate sample variances of R within s (denominator n_s−1), recomputed each epoch. Define the normalized update error vector

    g_t = sum_i ((W[t,i] - u_i) R_i)
          / sqrt(1e-24 + sum_s p_s² (1/b_s - 1/n_s) V_s).

The denominator measures variation under uniform sampling without replacement in each stratum. The common normalization by total priority cancels. The service tracks both momentum error M and accumulated update error P, starting from zero vectors M_(-1) and P_(-1) in each case and block.

    M_t = 0.65 M_(t-1) + g_t
    P_t = P_(t-1) + M_t
    E = sqrt((sum over t = 0..3 of (||M_t||₂² + 0.25 ||P_t||₂²)) / 4)

These tracking states are separate from Adam's moments. All epochs contribute even if the final error is small. The individual limit applies to E in **every** cohort of every regime. The pooled limit applies to sqrt(sum of E² over the 12 cases / 12). Both limits in each row are inclusive.

| Block | Pooled RMS ceiling | Individual ceiling |
|---|---:|---:|
| Forecast | 0.107 | 0.128 |
| Mortality | 0.18725 | 0.224 |
| Calibration | 0.107 | 0.128 |
| Domain | 0.14445 | 0.1728 |
