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
The full verifier Python process (imports, all calls and scoring included)
has a 560 second wall limit inside the 600 second job. Its peak Linux
ru_maxrss divided by 1024 must be at most 3072 MiB. The container has
4096 MiB of memory. Use one process. The four thread settings for OpenBLAS,
OpenMP, MKL and Torch are 2. Leave them unchanged.

The verifier checks the fixed files and method prefix by hash, parses the
module (PanelVAE and intervene must remain last at their respective scopes),
and checks input data, parameter and buffer values, evaluation mode and
parameter gradient flags across calls. One unscored boundary call at
the tiny shape includes zeros in both controls and both tracer endpoints.
The first scored call is repeated at the end (26 calls in total). Absolute elementwise
differences in both outputs must be at most 1e-5. All output constraints
apply to boundary and repeat calls too.

## Measurement domain

Each cohort is a synthetic targeted RNA assay with 72 aligned genes. Cells
come from six related populations. A cell has one unobserved lineage, three
continuous transcriptional programs and additional small gene-specific
biological variation. Activity varies within samples, between donors and
between the two conditions, with lineage-specific responses. Frequencies can
be very unequal and can change between sublibraries. Donor and condition
effects in the clean profile are part of the target. There are no labeled
target cells or paired repeated measurements of the same cell.

All inputs are NumPy arrays. Each scoring call has B=24 sublibraries (blocks)
with 36 cells each, N=864. The tiny shape check uses B=4 with two cells each. Row i always denotes
the same cell across cell-indexed arrays. Scored rows are shuffled. Every identifier
and axis starts at zero. A block number b identifies donor b//4, condition
(b%4)//2 (0 baseline, 1 challenged), and sublibrary b%2. No time, spatial
ordering, padding, missing genes, causal cutoff, or boundary extension applies.
The entire cohort is available together. Each regime rotates the six
lineages through six ranks of nominal abundance across its cohorts. Actual
frequencies fluctuate by donor, condition and sublibrary. Genes are in model vocabulary order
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
cell-specific exposure along the supplied log-efficiency axis, plus the
unrecorded processing effects below. Exposure can correlate with biology
and has shared and individual components. The track and fraction readings have independent measurement noise of roughly
0.32 exposure units and 0.045 fraction units respectively before clipping.
The library budget applies to the normalized distorted mixture. Counts have
negative-binomial overdispersion, variable depths (hundreds to a few thousand expected molecules),
partial probe failures and excess zeros. Zero observations are genuine assay
outcomes. There are no exact efficiency, depth, dropout, activity or mixing
labels. The public shape fixture has no statistical interpretation.

### Unrecorded processing effects

Each cell has a bead lot and an RNA preservation state, each binary.
The four joint states recur throughout the cohort. Proportions vary with
block, condition, lineage and activity. A particular block may lack a state.
The log capture response includes a signed gene profile for each factor
and a profile for their interaction. Main effects reverse sign between
levels, with modest per-cell amplitude variation. The interaction changes
sign when either level alone changes. Each main profile has a cohort
component, a shift between conditions and a specimen-specific deviation
shared by both sublibraries of that donor and condition. The interaction
profile is shared across the cohort. These log effects add to the block
and exposure terms on the entire ambient-cell mixture before library
normalization. Neither control table contains the unrecorded responses.
The clean target excludes all capture effects.

Across the panel the common main effects typically have log SD 0.65–0.85,
specimen deviations about 0.4, condition deviations about 0.2–0.35 and
interactions about 0.1–0.25. Some genes with strong responses also mark
lineage. Unknown profiles, frequencies, noise levels and biological shifts
vary across cohorts. No technical group predictions or IDs are requested.
All four evaluation regimes combine these effects. They emphasize,
respectively, condition-dependent capture drift, high ambient contamination,
uneven processing group prevalence and dropout with overdispersion.
No regime identifier is supplied.

## Return contract and hard constraints

Return a Python tuple (P,H) of two ordinary finite NumPy arrays of native
float32 or float64. P has shape (N,72) and contains estimated clean fractions.
Every entry must be nonnegative, and each row sum must differ from one by at
most 1e-5. H has shape (N,4,24) in cell, posterior token, feature order. It is
an additive adjustment in model units. For every cell the RMS across its 96
entries must be at most 0.25. For each cell and feature, the absolute mean
across the four tokens must be at most 1e-5. This preserves the pooled
comparison vector while allowing changes to detailed reconstruction memory.
A zero adjustment satisfies the memory constraints. These checks use float64. Any contract failure,
exception, invalid shape, or nonfinite score fails the task.

## Measurement and scoring

The verifier uses a separate frozen model. `panel.encode_panel` on the
row concatenation of P then Y produces posterior means. It converts to
float32, divides each row by its sum, scales by 10000 and takes natural log1p
before encoding all genes. Read out the first N unadjusted token arrays to obtain the
baseline decoder fractions Q0. Then add H in float32 to the first N token
arrays only.
`panel.readout` gives mean-pooled vectors and decoder mean fractions from
the same adjusted tokens. All model operations run in float32. Readouts are
converted to float64 for statistics. Vectors must be finite and every decoded
fraction in Q and Q0 finite and strictly positive. Q denotes the first N decoded rows.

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
3. **Context** groups cells by (block, hidden bead lot, hidden preservation
   state). For each nonempty group, take RMS of its 24-dimensional
   mean E vector. Average those values weighted by group cell count.
   Equivalently, sum the Euclidean norms of the group sums of E and
   divide by N times sqrt(24).
4. **Expression** measures decoded accuracy and the fraction of reconstruction
   error remaining after intervention. Let L(U,V) be the sum over cells and
   genes of (sqrt(U_ig) − sqrt(V_ig))². The score is
   sqrt(L(Q,Y)/(2N)) + 0.25 × L(Q,P)/max(L(Q0,P),1e-12).
   Both terms use float64, including the original returned P converted to
   float64 without rescaling. The first term is the RMS Hellinger distance
   to clean cells. The second compares the adjusted and original decoder
   against the same proposed cellular fractions.
5. **Contrast** uses D = log1p(10000 Q) − log1p(10000 Y). For each donor and hidden
   lineage pair with at least four cells in each condition, compute the
   challenged mean D row minus the baseline mean D row within that pair.
   Pool both sublibraries of each condition with equal cell weight. Take
   RMS across the resulting eligible pair × gene matrix. Every eligible pair
   has equal weight. At least eight pairs qualify in every scored cohort.

There is no classification cutoff, neighbor ordering or tie resolution.
Each of the four regime scores is the arithmetic mean of six separately
simulated cohort score vectors. The pooled vector is the arithmetic mean of the four
regime vectors. Reward is 1.0 exactly when all hard constraints hold, the
pooled vector meets every pooled ceiling and **each** regime meets every
regime ceiling. Otherwise reward is 0.0. All comparisons are inclusive, using
unrounded float64 scores with no extra tolerance.

Each column below gives the five ceilings for the indicated average.
Drift means condition-dependent capture drift, Ambient means high ambient
contamination, Prevalence means uneven processing group prevalence, and
Dropout means dropout with overdispersion.

| Error | Pooled | Drift | Ambient | Prevalence | Dropout |
|---|---:|---:|---:|---:|---:|
| Identity | 0.183 | 0.18 | 0.199 | 0.187 | 0.193 |
| State | 0.087 | 0.085 | 0.094 | 0.088 | 0.09 |
| Context | 0.0335 | 0.0328 | 0.0368 | 0.034 | 0.0335 |
| Expression | 0.325 | 0.325 | 0.335 | 0.332 | 0.334 |
| Contrast | 0.193 | 0.19 | 0.205 | 0.199 | 0.192 |
