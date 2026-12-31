# Single-cell recovery from overlapping lysate pools

## Deliverable

Complete the body of the final method `PanelVAE.intervene` in `panel/vae.py`.
Keep everything through the method signature byte-for-byte unchanged. Place
imports and any helper definitions inside that method. The contract, smoke check, all other package files,
the frozen weights and the panel calibration are fixed. Only that method is
submitted. Keep the existing entries in `panel/` with no additions except
`__pycache__`. There is no CLI or separate prediction file. The model is passed
as `self` in CPU eval mode with parameter gradients disabled. Input gradients
are available. The installed Python 3 scientific stack is available offline.

The verifier invokes this method by keyword on each cohort. Calls are
independent. Use only the supplied data and fixed model. Leave inputs, model,
package, runtime and other calls unchanged. No training on other cohorts, file
I/O for additional data, network access or verifier interaction. Keep results
deterministic and independent of call order. Two CPU cores are available.
The full verifier Python process (imports, all calls and scoring included)
has a 560 second wall limit inside the 600 second job. Its peak Linux
ru_maxrss divided by 1024 must be at most 3072 MiB. The container has
4096 MiB of memory. Use one process. The four thread settings for OpenBLAS,
OpenMP, MKL and Torch are 2. OpenMP uses passive waiting. Leave these
settings unchanged.

The verifier checks the fixed files and method prefix by hash, parses the
module (PanelVAE and intervene must remain last at their respective scopes),
and checks input data, parameter and buffer values, evaluation mode and
parameter gradient flags across calls. One unscored boundary call at
the tiny shape includes zeros in both controls and both tracer endpoints.
The first scored call is repeated at the end (74 calls in total). Absolute elementwise
differences in both outputs must be at most 1e-5. All output constraints
apply to boundary and repeat calls too.

## Measurement domain

Each cohort is a synthetic targeted RNA assay with 72 aligned genes. Cells
come from six related populations. A cell has one unobserved lineage, three
continuous transcriptional programs and additional small gene-specific
biological variation. Activity varies within samples, between donors and
between the two conditions, with lineage-specific responses. Frequencies can
be very unequal and can change between sublibraries. Donor and condition
effects in the clean profile are part of the target. No labeled target
cells or pure target libraries are available.

All inputs are NumPy arrays. Each scoring call has B=24 sublibraries (blocks)
of 24 cells and 24 wells each, N=576. A row i indexes both a source cell
and its primary well. These are different objects. Row i of the outputs
refers to the original cell. Row i of counts, track and tracer refers to
the well. Both belong to block[i]. All indices are zero based. Block b
identifies donor b//4, condition (b%4)//2 (0 baseline, 1 challenged) and
sublibrary b%2. The whole cohort is available at once. There is no time
axis or spatial ordering. Each regime rotates six ranks of nominal
lineage abundance three times across eighteen cohorts. Actual frequencies fluctuate by
donor, condition and sublibrary. Genes are in vocabulary order 0 through
71, including zeros. Never reorder returned rows or genes.

### Physical layout

Every consecutive triple of scored rows (3k, 3k+1, 3k+2) is one group
from a single block. Groups are shuffled together across the cohort.
Let j(i) be the next row cyclically **inside that triple**. Well 0 contains
aliquots of cells 0 and 1, well 1 of cells 1 and 2, well 2 of cells 2 and 0,
and likewise for every triple. There is no mixing across triples except
for the separate ambient background. The unscored interface case has B=4
and N=8, two rows per block. It tests only the interface, invariants and
finite readout. It has no pooling layout or statistical meaning.

| Argument | Shape and dtype | Meaning |
|---|---|---|
| counts | N × 72 int64 | Nonnegative observed molecule counts, positive row totals |
| block | N int64 | Source and well to sublibrary assignment |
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

### Source, pooling and capture model

For hidden lineage k and activity vector w, Y is the row normalization
of reference[k] multiplied elementwise by exp(w @ programs[k] + ε).
The three activities have typical magnitude of order one and lie within
±2.3. Gene-specific biological fluctuations ε have log SD about 0.15.
This clean Y, including the fluctuations, is the target.

Cell i has positive RNA yield M_i and sends fraction s_i to well i
and the remaining 1−s_i to the preceding well. Relative log yields
range from −1.2 to 1.2 with lineage and activity dependence and individual
variation (roughly 0.3–0.5 log SD). The two replicate lanes use opposite flow
directions. In condition c, the nominal log odds of s_i are d_c in
sublibrary 0 and −d_c in sublibrary 1, shared across donors. Each d_c
has unknown sign and magnitude about 0.88–1.24. Signs can reverse between
conditions. Add a block deviation (about 0.19 log odds SD) and an individual
deviation (about 0.14 log odds SD), then convert log odds to a fraction
and clip to [0.2,0.8]. For j = j(i) the cellular
share of i in well i is

    r_i = M_i s_i / (M_i s_i + M_j (1−s_j)).

The pre-capture composition in well i is

    (1−f_i) [r_i Y_i + (1−r_i) Y_j] + f_i ambient[block[i]].

Ambient profiles vary around local and cohort mean compositions. The
ambient fraction f_i ranges from 0.015 to 0.60. Capture multiplies this
mixture gene by gene by the exponential of the sum of block log efficiency,
true exposure times axis, and the processing response below. Normalize to
sum one before applying the well's library budget. Exposure has shared and
individual components. Exposure and processing prevalence can correlate
with the primary source's lineage and activities. The track and tracer
readings have independent noise of about 0.32 exposure units and 0.032
fraction units respectively before clipping tracer.

Libraries have independent variable budgets (400–8500 expected molecules
before losses). Individual probe failures can reduce expected counts to
5–25% of their original values. Sampling is negative binomial with variance
μ + μ²/θ for mean μ and gene-dependent θ roughly 40–90, followed by excess
zeros more common at low signal. If the entire well is zero, counts are
resampled from the negative binomial until the sum is positive. If the entire well is zero, counts are
resampled from the negative binomial until the sum is positive. Zero counts are genuine outcomes. No
exact yield, split, depth, dropout, efficiency or activity labels are given.

### Unrecorded processing effects

Each well has a bead lot and an RNA preservation state, each binary.
The four joint states recur throughout the cohort. Proportions vary with
block, condition, lineage and activity. A particular block may lack a state.
Represent their levels by a and b in {−1,+1}. The log capture response
is a h₁ u₁ + b h₂ u₂ + a b u₁₂, with positive amplitudes h₁,h₂ near one
(about 0.09 SD, bounded to [0.65,1.35]). The interaction changes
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
respectively, condition-dependent flow and capture drift, high ambient contamination,
uneven processing group prevalence with heterogeneous yields and dropout with overdispersion.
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
A zero adjustment satisfies the memory constraints. These checks use
float64. Any contract failure,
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
2. **State** protects variation within lineages and between sources sharing
   wells. Let U be E centered by the mean E of each row's hidden lineage
   across the cohort. Separately let V be E centered by the mean E of each
   row's triple. State is sqrt((RMS(U)² + RMS(V)²)/2).
3. **Context** groups wells by (block, hidden bead lot, hidden preservation
   state). For each well i let weak(i) = i if r_i < 0.5, otherwise j(i).
   For every nonempty group G compute both the Euclidean norm of the sum
   of E_i over i in G and the Euclidean norm of the sum of E_weak(i)
   over i in G. Add both norms across all groups and divide by
   2 N sqrt(24). A source that is weaker in two wells contributes twice
   in the second sum.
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

No classification decisions or estimated technical labels are scored.
Each of the four regime scores is the arithmetic mean of eighteen separately
simulated cohort score vectors. The pooled vector is the arithmetic mean of the four
regime vectors. Reward is 1.0 exactly when all hard constraints hold, the
pooled vector meets every pooled ceiling and **each** regime meets every
regime ceiling. Otherwise reward is 0.0. All comparisons are inclusive, using
unrounded float64 scores with no extra tolerance.

Each column below gives the five ceilings for the indicated average.
Drift includes a reversal of flow direction between conditions and stronger capture drift, Ambient means high ambient
contamination, Prevalence means uneven processing group prevalence with heterogeneous yields, and
Dropout means dropout with overdispersion.

| Error | Pooled | Drift | Ambient | Prevalence | Dropout |
|---|---:|---:|---:|---:|---:|
| Identity | 0.185 | 0.166 | 0.212 | 0.199 | 0.176 |
| State | 0.0815 | 0.073 | 0.093 | 0.0875 | 0.078 |
| Context | 0.0313 | 0.028 | 0.0356 | 0.0335 | 0.03 |
| Expression | 0.312 | 0.305 | 0.324 | 0.319 | 0.314 |
| Contrast | 0.192 | 0.183 | 0.21 | 0.204 | 0.19 |
