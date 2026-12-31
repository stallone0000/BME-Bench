# External vocabulary transfer contract

## Execution

Each case is a pair of independently sampled inpatient cohorts. Reference means the hospital whose code lookup is already installed. External means the hospital requesting that lookup. Both catalogs describe the same variants inside each matched family. Their within-family identifiers differ by an unknown bijection. No patients are paired across sites.

Implement both of these instance methods after the existing `# Extension boundary` markers.

* `embeddings.Episodes.summarize(self, features, adjacency, visits, tokens)` is called first on the reference, then on the external site, with separate instances. Return any in-memory site summary you want.
* `graph_model.Transfer.crosswalk(self, reference, external, pins)` receives the two returns in that order on the external encoder. Return one probability array.

Keep both files byte-for-byte unchanged before their markers. Keep the markers and preserve the base classes and inherited behavior. Both modules must be extended. Helper modules in the workspace are allowed. Leave all other supplied Python files unchanged. The verifier checks the frozen files and prefixes, then runs the supplied worker with Python 3 on two CPU cores. Use only the argument data and installed packages. No side channels, evaluator access, monkey patching, process inspection, remote resources or prior-case state. Constant mathematical tables may be cached. Each case is independent. Ensure deterministic results and seed any randomness. The worker initially uses one thread per numerical library. The persistent worker runs all 144 pairs within the overall 600 second verification budget. There is no speed score.

## Arrays and coding units

There are F families, with F a multiple of four from 4 to 48. There are exactly ten variants per family and N = 10 F nodes per site. All indexing is zero-based unless the auxiliary embedding convention below says otherwise. All inputs are dense NumPy arrays, read-only by contract. Within an array, node ID 10f+i means variant i in family f. IDs have no cross-site meaning below the family level except for certified pairs.

A specialty panel b comprises four families 4b+d, in this order.

| d | Family | Meaning of increasing reference index |
|---|---|---|
| 0 | Condition subtypes | Unordered |
| 1 | Drug products of a common ingredient and form | Increasing strength, measured in rank steps |
| 2 | Numerical assay | Increasing decile, from lowest 0 to highest 9 |
| 3 | Procedure variants | Unordered |

External indices have no ordinal meaning, including for drugs and assays. Strength differences are ordinal. No conversion to mass units or reassignment of deciles is involved.

* `features` is float32 [N,24], one dimensionless representation per node after the supplied graph encoder. The encoder starts from a site-specific description table. The two tables capture shared clinical and variant attributes but the coordinate frames can differ by an unknown orthogonal transformation with domain-dependent distortion, offsets and independent description noise. The unrefined tables are unavailable to the callbacks.
* `adjacency` is float32 [N,N], binary, symmetric, diagonal zero. A one denotes an untyped ontology relation. Neighborhoods reflect hierarchies, proximity among ordered variants and mappings between related families in the same domain. Edges can be missing or extraneous. Zero means no recorded edge.
* `visits` is int64 [V,2,4], 1 to 4096 admissions at this site. Row v contains one complete admission. Each day has exactly one entry per domain d with a node ID from family 4b+d for that admission's panel b. The two days are admission day and the following calendar day, in that order. All four events on a day are simultaneous for this task. Keep repeated codes. There are no gaps, masks, special tokens, midnight offsets to estimate, truncation, carry between rows or padding. This is retrospective, so both days and all rows may be used together. Row order does not indicate follow-up across admissions.
* `tokens` is float32 [V,2,4,24] in identical order. It is the existing embedding layer output with the encoded concept table, common age index 60, visit rank 1, record ranks 1 and 2, and domain indices 1 through 4 in slot order. These auxiliary indices are fixed metadata.
* `pins` is int64 [F,10]. Exactly two external variants per family have distinct certified reference indices in 0 through 9. The eight unresolved entries are -1. A certified reference variant is never a possible target of another row.

The populations share latent care pathways. Severity affects the joint distribution of diagnoses, strengths, tests and interventions. Repeat measurements can persist, move locally or jump. Case mix, order preferences, documentation quality and catalog coverage in observed admissions can vary across hospitals. A code need not occur in any admission. Every catalog entry still has a counterpart.

## Output and hard invariants

Return a NumPy float64 array P of shape [F,10,10]. P[f,i,j] is the probability assigned to reference variant j for external variant i of family f. Every entry must be finite and in [0,1]. Each row must sum to one within absolute error 1e-7. Certified rows must be exactly one-hot and other rows must assign exactly zero mass to their certified columns. Cross-family transfers are impossible by shape. No column normalization is required for unresolved columns. Violating any invariant on any case fails the task. The grader uses probabilities directly, without rounding, clipping, argmax or tie breaking except for the explicit log floor below.

## Evaluation

Let y be the hidden reference variant of a row and p its probability vector. Use only unresolved rows for the first four metrics. Within a pair take the arithmetic mean over all eligible rows, with equal weight per row.

1. Condition and procedure log loss in nats is the mean of `-ln(max(p[y], 1e-8))`.
2. Drug Brier loss is the mean of `sum_j (p[j] - 1[j=y])²`. No division by ten.
3. Assay displacement in decile steps is the mean of `sum_j p[j] abs(j-y)`.
4. Large ordinal error mass is the mean of `sum_{j with abs(j-y)>=2} p[j]` over drug and assay rows together.
5. Admission lookup RMSE uses the frozen reference description table X before graph refinement, in its original 24 coordinates. For each external occurrence (f,i), the transferred vector is `sum_j P[f,i,j] X[10f+j]` and the target is `X[10f+y]`. Include certified occurrences. Average each set of eight vectors within its admission, then take the mean squared difference across all admissions and all 24 coordinates. Use no auxiliary embeddings, normalization or frequency correction. Take the square root only after aggregating the pair MSEs.

There are 12 hidden regimes of 12 pairs each. For each metric, average pairs equally within each regime and separately across the entire suite. Apply the last metric's square root to each such mean. All comparisons use float64 and inclusive upper bounds. Reward is 1.0 only if the hard checks, all five pooled bounds and all five safety bounds in every individual regime pass. Otherwise it is 0.0.

| Quantity | Pooled ceiling | Per-regime ceiling |
|---|---:|---:|
| Condition and procedure log loss | 0.300 | 0.605 |
| Drug Brier loss B | 0.158 | joint limit below |
| Assay displacement D | 0.0635 | joint limit below |
| Large ordinal error mass S | 0.042 | 0.069 |
| Admission lookup RMSE | 0.138 | 0.200 |
| Joint ordinal error `sqrt(B² + (3D)²)` | — | 0.3745 |
| Assay displacement with a surcharge for large ordinal errors `D + S` | — | 0.156 |

Both joint bounds use regime means. The surcharge adds one decile step per unit of large ordinal error mass. The quadratic bound constrains both ordinal domains even when only one of them deteriorates. All figures are benchmark limits on synthetic data and have no clinical decision role.
