# Recording and report reconciliation

## Call boundary

Implement `Projector.forward(self, beats, reports)` below the exact line
`# Editable projection layer` in `/workspace/utils_builder.py`. Keep that marker and all preceding bytes intact. Keep Projector a subclass of Alignment. You may add local helper modules. The verifier imports Projector from that file with /workspace first on the import path. It constructs a fresh instance with no arguments and calls it as a PyTorch module under no_grad for each batch, with CPU float32 as the tensor default. Local gradient contexts are allowed.

Inputs are writable C-order NumPy float32 arrays. Return a Python tuple (X,Y) of two floating NumPy arrays of shape (64,6). The evaluator casts to little-endian float32, then requires all entries finite and in [-4,4]. X follows the input ECG order and Y follows the input report order. No permutation is returned. Both arrays are estimates of the same underlying subject-level attributes, expressed in normalized units. You may use both inputs for both estimates. Missing observations never excuse missing outputs.

The whole batch is available at once. Each batch is independent. There is no causal or streaming restriction inside a batch. Use only that call's observations, the public specifications and local numerical libraries. No persistent information between calls, fixture lookup, hidden files, verifier interaction, downloads or external processes. Be deterministic, keep stdout empty including at import and send any diagnostics to stderr. Use at most two CPU threads and keep total working memory including the evaluator under 3 GiB. The complete 360-call evaluation has a 600 s limit. An import or call failure, invalid result, altered fixed code or incomplete run fails the task. The smoke fixture checks only the interface.

## Observation model

A batch holds 64 distinct subjects. Every report belongs to exactly one recording and vice versa. Both orders are shuffled. There are no subject identifiers. Repeated or nearly identical field combinations are possible. The population contains close morphological neighbours and changes across acquisition sites.

* `beats[i,b,l,k]` has shape (64,7,8,200), in mV. Lead order is I, II, V1, V2, V3, V4, V5, V6, the eight independent channels of a conventional 12-lead acquisition. Each b is a separate beat from the same subject. No inter-beat intervals can be inferred from b.
* The 250 Hz clock is shared by all channels in a beat. The zero-based index k has time 4(k−80) ms relative to a noisy R trigger. The panel covers [−320,480) ms, last sample +476 ms. There is no wrap, implicit padding, or assumed continuation. All timing targets refer to the actual R component centre. Trigger jitter is common to all waves of one beat. There is additional beat variability in amplitudes, intervals and widths.
* An unavailable channel for a beat is entirely NaN. Other samples are finite but may include baseline wander, mains interference, muscle noise and localized electrode transients. Nuisance processes need not be stationary or equal across leads.
* `reports[j,d]` has shape (64,6). It contains extracted structured fields in the same normalized coordinates as the outputs. Fields are noisy, quantized to steps of 0.2, with occasional larger transcription errors and an unknown common additive calibration offset per batch and field. Typical random errors are a few tenths of a unit. A NaN marks an omitted field. At least three fields are present per row. Values may lie outside the latent ranges. No field is an exact key.

### Coordinate conventions

Physical value = centre + scale × normalized value. Ranges below are inclusive bounds for the clean subject attributes, before observation error. They do not constrain report values or replace the output guard.

| d | Attribute | Unit | Centre | Scale | Clean range |
|---|---|---|---:|---:|---:|
| 0 | P centre to R centre | ms | 164 | 32 | 98 to 232 |
| 1 | Q centre to S centre | ms | 82 | 15 | 54 to 119 |
| 2 | R centre to T centre | ms | 276 | 34 | 205 to 352 |
| 3 | Frontal R vector angle | degrees | 38 | 32 | −42 to 122 |
| 4 | Signed lateral T component height | mV | 0.26 | 0.13 | −0.12 to 0.56 |
| 5 | Signed lateral ST component level | mV | 0.015 | 0.079 | −0.16 to 0.20 |

These are source parameters of a pulse phantom. Intervals are positive centre separations, not clinical onset/offset measurements. The angle increases from lead I at 0° toward lead II at +60°. Both limb R amplitudes are projections of the same frontal vector. Angular errors use ordinary subtraction without wrapping. V1 through V6 exhibit anterior-to-lateral R progression. Q and S are negative components bordering the R pulse. They need not produce distinct observable minima. Amplitudes are signed relative to the undisturbed isoelectric baseline and exclude overlapping waves. Lateral refers to nominal unity response in V4–V6 before channel-specific scatter and beat modulation. An inverted T still has a positive R-to-T interval.

Instrument characterization for identifiability follows. The component envelopes are approximately Gaussian apart from a rounded ST plateau. The small positive lateral P has typical width (standard deviation) 26 ms. The R lies about 48% of the way from Q to S. Widths of Q, R and S are approximately 11%, 14% and 13% of Q-to-S separation, respectively. Lateral R amplitude is of order 1 mV, with both flanking components typically about a quarter as large. The T width is typically 51 ms. The ST plateau rises near 0.88 times Q-to-S separation after R and falls near +169 ms with transitions on the order of 10–20 ms. These descriptors refer to separate components before summation. All beats share the same underlying subject targets even when a component is weak.

## Acceptance

Let C be the hidden 64×6 normalized physiological matrix in ECG order. Let π(i) be the unique report index paired with ECG i, and B[i] = Y[π(i)]. Use the following per-batch quantities. All means over entries give each selected entry equal weight unless indicated.

1. **Timing** is mean |X−C| over columns 0 through 2.
2. **Spatial** is mean |X−C| over columns 3 through 5.
3. **Report** is the weighted mean |B−C| over all entries. The weight is 3 where the corresponding input report field was omitted, 1 elsewhere. Divide by the sum of weights.
4. **Pair loss** is symmetric cross entropy. For matrices U,V let h be the square root of half the lower median of all 4096 squared row-pair distances, clamped after the square root to [0.1,10]. The lower median is sorted element 2047 indexed from zero. Set L[i,j] = −||X[i]−B[j]||²/(2 h² × 0.045), with h computed on X,B. Let r and c be the softmax of L over columns within each row and over rows within each column respectively. Average −(ln r[i,i] + ln c[i,i])/2 over i. The implementation uses stable log softmax.
5. **Geometry** uses the discrepancy D(U,V) given by the third return of the fixed Alignment.evaluate(U,V). The batch contribution before taking a square root is (D(X,B)+D(X,C)+D(B,C))/3. Details below.
6. **Review fraction** counts each ECG once if its assigned report is wrong or min(r[i,i], c[i,i]) < 0.65. Divide by 64. Assignment is the one-to-one maximum total logit matching. Exact ties use the first result of the installed scipy.optimize.linear_sum_assignment on the negative logit matrix with columns restored to original report order, rows in ECG order and no perturbation. This check counts even confident mislinks.

For D(U,V), append a constant 2 to each row then normalize each row to unit Euclidean length, yielding A and F. For each ordered matrix pair (A,A), (F,F), (A,F), compute its own h as above on the normalized rows including diagonal pairs. For rows a,b, let d=a−b, s=−a, t=−b. The matrix entry is

    exp(−||d||²/(2h²)) × (s·t + d·t/h² + ||d||²/h⁴ − 7/h²).

Set each matrix diagonal to zero. For each of the three unordered pairs of these matrices M,N, take

    1 − (sum(M*N) / sqrt(sum(M*M) × sum(N*N) + 1e−8))²

where products inside sums are elementwise. D is the sum of those three values. The fixed prefix in utils_builder.py specifies the exact PyTorch CPU float32 evaluation order for logits, pair loss and D. The evaluator uses a fresh Alignment in its default training mode, updating bandwidth on each call. Geometry terms are averaged in float32 within a batch. The physical errors use float64 targets. All batch reductions across batches use float64.

Each of 12 hidden regimes has 30 batches. Compute each column's arithmetic mean over batches, separately for each regime and also over the entire suite. For geometry take the square root **after** averaging the raw batch contributions in the relevant pool. All six pooled values and every regime's six values must be at or below the applicable limits, without rounding or tolerance. Passing earns 1.0, otherwise 0.0.

| Limit | Timing | Spatial | Report | Pair loss | Geometry | Review fraction |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 0.080 | 0.090 | 0.140 | 0.314 | 0.196 | 0.201 |
| Each regime | 0.093 | 0.106 | 0.178 | 0.503 | 0.255 | 0.475 |

In addition, the second-largest of the twelve regime geometry values must be ≤ 0.222. Equivalently, at most one regime may exceed 0.222, and none may exceed 0.255. Repeated values count separately.
