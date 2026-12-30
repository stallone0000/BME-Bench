# Paired panel recovery

## Deliverable

Complete the body of the final method `PanelVAE.intervene` in `panel/vae.py`.
Keep everything through the method signature byte-for-byte unchanged. Place
imports and any helper definitions inside that method. All other package files,
the frozen weights and the panel calibration are fixed. Only that method is
submitted. There is no CLI or separate prediction file. The model is passed
as `self` in CPU eval mode with parameter gradients disabled. Input gradients
are available. The installed Python 3 scientific stack is available offline.

The verifier invokes this method by keyword once per cohort. Calls are
independent. Use only the supplied data and fixed model. Leave inputs, model,
package, runtime and other calls unchanged. No training on other cohorts, file
I/O for additional data, network access or verifier interaction. Keep results
deterministic and independent of call order. Two CPU cores are available.
Allow for all cohorts and scoring within 600 seconds and 3 GiB total memory.

## Measurement domain

Each cohort is a synthetic targeted RNA assay with 72 aligned genes. Cells
come from six related populations. A cell has one unobserved lineage, three
continuous transcriptional programs and additional small gene-specific
biological variation. Activity varies within samples, between donors and
between the two conditions, with lineage-specific responses. Frequencies can
be very unequal and can change between sublibraries. Donor and condition
effects in the clean profile are part of the target. There are no labeled
target cells or paired repeated measurements of the same cell.

All inputs are NumPy arrays. Each scoring call has B=32 sublibraries (blocks)
and N=36B cells. The tiny shape check uses B=4 and N=2B. Row i always denotes
the same cell across cell-indexed arrays. Rows are shuffled. Every identifier
and axis starts at zero. A block number b identifies donor b//4, condition
(b%4)//2 (0 baseline, 1 challenged), and sublibrary b%2. No time, spatial
ordering, padding, missing genes, causal cutoff, or boundary extension applies.
The entire cohort is available together. Genes are in model vocabulary order
0 through 71, including zero counts. Never reorder returned rows or genes.

| Argument | Shape and dtype | Meaning |
|---|---|---|
| counts | N × 72 int64 | Nonnegative observed molecule counts, positive row totals |
| block | N int64 | Cell to sublibrary assignment |
| standard | B × 72 int64 | Independent pooled calibration counts measured with block capture |
| empty | B × 72 int64 | Independent counts sampling ambient composition before capture distortion |
| axis | 72 float64 | Known dimensionless log-efficiency response per unit of technical exposure, zero gene mean and unit population SD |
| track | N float64 | Noisy signed exposure reading in those units |
| tracer | N float64 | Noisy estimate of ambient molecule fraction before capture, clipped to [0,0.65] |
| reference | 6 × 72 float32 | Clean positive compositional anchors, one per lineage |
| programs | 6 × 3 × 72 float32 | Signed natural-log relative abundance changes per unit activity for each lineage and program |

The last two arrays come from `panel/panel.npz`. The standard's pre-capture
composition is the arithmetic mean of the six anchors. The standard undergoes
block-specific gene efficiencies only. Both control tables are noisy count
samples with positive row sums and may have zeros. Neither supplies cell labels.

Program effects are additive on the log abundance scale before compositional
normalization. Unit activity is a substantial physiological shift, with
activities typically of order one, bounded by ±2.3. Individual log abundances
also fluctuate by roughly 0.08 SD. The hidden target Y is the resulting clean
cell composition, before ambient contamination or any capture effects. Ambient
molecules mix in linearly with cell molecules and can make up about half a
library. The mixture is subject to multiplicative block-by-gene biases and
cell-specific exposure along the supplied log-efficiency axis. Exposure
can correlate with biology and has shared and individual components. The
track and fraction readings have independent measurement noise of roughly
0.32 exposure units and 0.045 fraction units respectively before clipping.
The library budget applies to the normalized distorted mixture. Counts have
overdispersion, variable depths (hundreds to a few thousand expected molecules),
partial probe failures and excess zeros. Zero observations are genuine assay
outcomes. There are no exact efficiency, depth, dropout, activity or mixing
labels. The public shape fixture has no statistical interpretation.

## Return contract and hard constraints

Return a Python tuple (P,H) of two ordinary finite NumPy arrays of native
float32 or float64. P has shape (N,72) and contains estimated clean fractions.
Every entry must be nonnegative, and each row sum must differ from one by at
most 1e-5. H has shape (N,4,24) in cell, posterior token, feature order. It is
an additive adjustment in model units. For every cell the RMS across its 96
entries must be at most 0.25. For each cell and feature, the absolute mean
across the four tokens must be at most 1e-5. This preserves the pooled
comparison vector while allowing changes to detailed reconstruction memory.
A zero adjustment is valid. These checks use float64. Any contract failure,
exception, invalid shape, or nonfinite score fails the task.

## Measurement and scoring

The verifier uses a separate frozen model. `panel.encode_panel` on the
row concatenation of P then Y produces posterior means. It converts to
float32, divides each row by its sum, scales by 10000 and takes natural log1p
before encoding all genes. Add H in float32 to the first N token arrays only.
`panel.readout` gives mean-pooled vectors and decoder mean fractions from
the same adjusted tokens. All model operations run in float32. Readouts are
converted to float64 for statistics. Vectors must be finite and every decoded
fraction strictly positive. Q denotes the first N decoded rows.

Normalize each pooled vector by dividing by the larger of its Euclidean norm
and 1e-12. Let E be the N × 24 matrix of normalized submitted vectors minus
the corresponding normalized clean vectors. Let A be the 6 × 24 matrix of
similarly normalized pooled vectors from encoding the six reference rows
without adjustment. RMS means square root of the unweighted arithmetic mean
of squares over all entries of its argument. All logarithms are natural.

1. **Identity** is RMS of E times the transpose of A, using matrix multiplication.
   It measures distortion of angular similarity to all six lineage anchors.
2. **State** is RMS of E after subtracting from each row the mean E row of
   its hidden lineage across the cohort. This measures lost within-lineage variation.
3. **Context** is RMS of the B × 24 matrix of block means of E. This penalizes
   technical displacement relative to the actual biology in each block.
4. **Expression** is the square root of the sum over cells and genes of
   (sqrt(Q_ig) − sqrt(Y_ig))² divided by (2N), with division inside the outer root.
5. **Contrast** uses D = log1p(10000 Q) − log1p(10000 Y). For each donor and hidden
   lineage pair with at least four cells in each condition, compute the
   challenged mean D row minus the baseline mean D row within that pair.
   Pool both sublibraries of each condition with equal cell weight. Take
   RMS across the resulting eligible pair × gene matrix. Every eligible pair
   has equal weight. At least one pair always qualifies.

There is no classification cutoff, neighbor ordering or tie resolution.
Each of 12 regimes is the arithmetic mean of its three independently sampled
cohort score vectors. The pooled vector is the arithmetic mean of the 12
regime vectors. Reward is 1.0 exactly when all hard constraints hold, the
pooled vector meets every pooled ceiling and **each** regime meets every
regime ceiling. Otherwise reward is 0.0. All comparisons are inclusive, using
unrounded float64 scores with no extra tolerance.

| Error | Pooled ceiling | Each regime ceiling |
|---|---:|---:|
| Identity | 0.1125 | 0.148 |
| State | 0.059 | 0.073 |
| Context | 0.0209 | 0.0265 |
| Expression | 0.0915 | 0.106 |
| Contrast | 0.185 | 0.250 |
