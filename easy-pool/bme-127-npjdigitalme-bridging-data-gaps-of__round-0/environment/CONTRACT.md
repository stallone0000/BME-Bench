# Bounded clinical replay

A source bank supports a rare-condition ICU mortality model. The target is retained in full. The service gives each selected condition equal total influence regardless of prevalence. Compression must preserve how the full bank would affect several updates at the supplied model state. There is no training or generalization score.

## Entry points

Work in the two existing Python modules. Keep the class names, bases and method signatures. You may add helper modules under the workspace. Leave the supplied backbone, decoder, discriminator, graph, sampler, seed utilities, package initializers and configuration intact. The verifier checks their file digests. It imports the extensions directly in a fresh Python interpreter for the suite. No executable entry point or saved files are consumed.

All methods must be deterministic, without cross-case state, external data, network access, changes to model state, input mutation or interaction with the grader. Use CPU double precision. The worker uses one numerical library thread, deterministic Torch operations and initial Torch and NumPy seeds of zero. Standard output is reserved for the harness. The complete verifier has 600 seconds, two CPU cores and a 3 GiB working memory budget. There are 12 independent cases. No partial credit.

### Source identity

`dataset.replay.ReplaySampler.sources(embedding, target, count)` is static. The input is a finite NumPy float64 matrix of nonzero condition vectors, an integer target row and an integer source count K. Vectors summarize diagnosis co-occurrence, physiological record distributions and shared medication. Return a NumPy integer vector of K distinct source row indices. Their cosine similarity to the target must be the K highest among all other rows, in descending order. Exact ties favor lower original row index. This result is checked separately.

The supplied training tensors cover those K sources only. Domain 0 denotes the retained target in the classifier. Source labels 1 through K follow the required order, independent of the order of admissions. No target data need to be reconstructed. Cases may have 3–64 condition rows, embedding width 2–32 and 2–16 sources, strictly fewer than the number of rows. Each source has 8–48 distinct stays with mortality fraction in [0.15, 0.45], at least two events and at least four survivors. Rows need not be contiguous by source.

### Admission responses

`models.replay.ReplayEncoder.responses(self, decoder, critic, demo, x, y, domain)` receives the current network state. The encoder is the supplied recurrent model with one binary logit, three context inputs, six time channels and hidden width 10. The next-hour decoder accepts 20 fused coordinates and predicts six channels. The conditional discriminator has input width 20, one prediction input, hidden width 12 and K+1 domain logits. All are in evaluation mode with gradients available. Calls use the supplied weights. Each stay begins with the model's default initial state.

| CPU tensor | Shape | Meaning |
|---|---|---|
| demo | N × 3 | (age in years − 60)/18 and two binary context indicators |
| x | N × 24 × 6 | First ICU day in increasing one-hour bins, already filled and standardized |
| y | N | Observed ICU mortality, 1 for death, 0 for survival |
| domain | N | Source labels as int64 |

All other tensors are float64. Physical units, centers and divisors for x are listed below. A standardized value of zero means the center. Missing measurements were filled within stay, with a fixed training center as fallback. Use the values as delivered.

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

Every entry must agree with the independent audit to absolute error at most `2e-9 + 2e-8 * abs(reference)`. Use the returned matrices as the first argument below.

### Distribution

`dataset.replay.ReplaySampler.compress(blocks, domain, y)` is static. The last two arguments are NumPy arrays equivalent to the tensors above. Return a finite nonnegative NumPy float64 vector w of length N. Each w_i is the conditional replay probability of admission i within its source. The service supplies the equal source factor separately.

For each source, exactly one death and three survivors must have strictly positive weights. All others must be zero. Each positive weight must be between 0.055 and 0.50 inclusive (absolute boundary tolerance 1e-9). For each source and each outcome separately, the total weight must equal the outcome's observed fraction in that source within absolute tolerance 1e-8. This preserves unit mass per condition and prevents compression from changing the clinical event mix. No synthetic admissions or substitutions between conditions are allowed.

## Error measures

Each block is audited on the full cohort. Let B_i be the independently computed response row for admission i in that block, and n_j the number of admissions in source j. The reference conditional weight is u_i = 1/n_j for i in j. Use the Euclidean norm on response coordinates.

For each source-outcome stratum s define n_s as its size, p_s = n_s/n_j, b_s = 1 for deaths and 3 for survivors. Let V_s be the sum of coordinate sample variances of B in s (denominator n_s−1). The dimensionless error of that block is

    E = || sum_i (w_i - u_i) B_i ||_2
        / sqrt(1e-24 + sum_s p_s^2 (1/b_s - 1/n_s) V_s).

This compares the full update discrepancy with the RMS fluctuation of uniform sampling without replacement at the same stratum budgets. The common source factor cancels. Discrepancies are summed as vectors before taking the norm. The retained target has zero discrepancy.

Both limits in each row are inclusive. Pooled RMS means sqrt(sum of E² over cases / 12). The individual limit applies to every case. All identity, response and distribution checks must pass in addition to all eight limits.

| Block | Pooled RMS ceiling | Individual ceiling |
|---|---:|---:|
| Forecast | 0.0220 | 0.0375 |
| Mortality | 0.0440 | 0.0630 |
| Calibration | 0.0245 | 0.0418 |
| Domain | 0.0192 | 0.0330 |
