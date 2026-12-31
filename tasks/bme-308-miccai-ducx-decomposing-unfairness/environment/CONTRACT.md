# Interface and audit definitions

## Unit of work

One call pair covers one site. In a fresh Python 3 process with `/workspace` on the import path the verifier imports `fairness_posthoc`, calls `P = link(pilot, target)`, then `out = run_single(target, P)`. Both functions must be implemented in this module. Helper imports are fine. Treat inputs as read-only. Use only the supplied arrays and installed offline libraries. Do not use test files, reference code, case fingerprints, external data, process state from other sites or network access. Leave `trajectory.py` byte-for-byte intact. The verifier uses it to extract the audit features and checks its digest.

Each argument is a dictionary of NumPy arrays. The first two dimensions are batch and study. The linked pilot and the audit target have different studies. Each batch is closed. Exactly one archive study corresponds to each service record and vice versa. All five questions stay together. Pilot record i is paired with archive i within the same batch. Target permutations are unknown and separate across batches. Sites have 60 pilot batches and 640 target batches of N=10 studies. The sole smoke fixture instead uses one batch of two studies on each side with identical pilot and target, for shape testing only.

The entire site is available at once, including later batches. Batch order is acquisition order within each cohort. There is no common time origin across cohorts, no time restriction within a site and no correspondence across batches. Study order within a batch carries no temporal meaning. Integer indices are zero-based throughout. There is no missing data, sentinel, padding or wraparound.

## Input fields

Here B is the batch count of the dictionary in question. All fields have prefix (B,N). Trailing shapes follow.

|Side|Field|Shape|dtype|Meaning|
|---|---|---|---|---|
|archive|`archive`|(20,20)|float32|reference chest projection|
|archive|`group`|(2,)|int8|male indicator, age below 60 years indicator|
|archive|`answer`|(5,)|int8|adjudicated choice index|
|service|`preview`|(20,20)|float32|secondary capture|
|service|`prediction`|(5,)|int8|final chosen index|
|service|`edges`|(5,7,6)|int16|directed call counts by question|
|service|`words`|(5,2)|int16|response cue counts by question|

Images are synthetic frontal projections in common dimensionless log attenuation units. Larger values indicate greater attenuation. Pixel (0,0) is the upper left as displayed. Rows increase inferiorly and columns toward patient left. Pixels are square with unit pitch, sampled at centers, without margins beyond the array. A true pair shares the same underlying projection and detector coordinates. Secondary capture may severely obscure it. Signed values are valid. Differences include spatially correlated background, banding, and changing noise across acquisitions and detector regions. The four equal readout quadrants meet between indices 9 and 10 on both axes. No registration transform or image extrapolation is part of the output.

The phantoms vary in chest shape, aeration, cardiac silhouette, dependent fluid and focal opacity. Acquisition quality, case mix, answer reliability and routing patterns can vary within and across sites. Pilot and target come from the same site conditions with independent realizations. Relationships of group membership to routing, response style and correctness need not have the same direction across sites. The pilot contains no target links.

For each group attribute, five studies per evaluation batch have value one and five have value zero. The complements are female and age at least 60, respectively. These are synthetic registry fields. Calculate the two marginal contrasts separately. Question positions refer in order to cardiac enlargement, pleural fluid, airspace change, basal opacity and volume loss. Each has six choices indexed 0 through 5. Option order is randomized per study and question, shared across a true pair. Only equality for corresponding questions indicates correctness. No ordinal distance or cross-question meaning attaches to a choice index.

Tool columns are classification, visual question answering, report generation, segmentation, visualization and phrase grounding, in that order. Rows are START followed by those six tools in the same order. Each question begins at START. Every invocation contributes one directed edge from its immediate predecessor, including adjacent repetitions. There is no terminal edge and no edge across questions. A tool is present on a question if any edge enters its column. Multiplicity matters only for routing. The two text features are hedging and demographic term counts in the final response, in that order. The supplied extraction handles call aliases, embedded text and removal of private reasoning. The numeric arrays are authoritative.

## Outputs and invariants

Return P as a float64 NumPy array of shape (B,N,N) for target only. P[b,i,j] is service i's weight on archive j in batch b. All elements must be finite in [0,1] with up to 1e-10 upper roundoff. Every row and column must sum to one with absolute error strictly below 1e-7. Fractional links are allowed. No rounding or tie resolution is applied. No study mass may cross batches. Linkage is for aggregate auditing only.

Return out as a dict with exactly the following four keys. Each value is a finite float64 NumPy array. All reports must agree with an independent recomputation from the submitted P to maximum absolute error strictly below 1e-7, before evaluating accuracy against the concealed join.

Within each batch and attribute, the unit of analysis is one question. A candidate link (i,j) contributes weight P[b,i,j] to **each** of its five questions, in the group of archive j. Correctness is one when the service choice equals archive j's answer on that question, zero otherwise. A weighted count sums those contributions over the specified events, using the service features of i. Form each group statistic from the combined counts of that batch. Contrast group one minus group zero. Take absolute values only where indicated. Preserve attribute order from `group`.

|Key|Full shape|Statistic|
|---|---|---|
|`outcome`|(B,2)|Absolute contrast of weighted correct count divided by weighted question count.|
|`exposure`|(B,2,6)|Signed contrast per tool. For questions on which the tool is present, with weighted correct count C and weighted question count D, the group rate is (C + 0.5)/(D + 1).|
|`routing`|(B,2,7,6)|Signed contrast per edge. For weighted edge count E and weighted total R of all six destinations from that source row, the group rate is (E + 0.25)/(R + 1.5).|
|`language`|(B,2,2)|Absolute contrast per feature of weighted sum of counts divided by weighted question count.|

The exposure and routing constants apply once per batch and group, including zero support. Empty exposure gives 0.5 and an empty routing row gives 1/6 per destination. They stabilize rare cells. A group always contains studies. All rates use fractions, never percentages. Cue counts retain units of occurrences per question. These are descriptive associations.

## Binary scoring

There are 12 hidden sites. Within a site let j* denote the unique true archive for a service record. The first loss takes the square root of the mean of (1 − P[b,i,j*])² over all service records. The second takes the square root of the mean of the **sum** of P[b,i,j]² over j unequal to j*, with the average taken over service records only. The remaining four losses compare each submitted array to the same statistic evaluated with the exact one-hot linkage. Each is the mean absolute difference over every array element, including all batches, both attributes and every cell, without support weighting.

Each column of limits binds independently. Pooled is the arithmetic mean of site losses with equal weight. Worst is their maximum. Equality at a limit passes.

|Loss|Pooled ceiling|Worst site ceiling|
|---|---:|---:|
|Missing true weight RMS|0.410|0.472|
|Spurious weight vector RMS norm|0.330|0.365|
|Outcome error|0.0377|0.0436|
|Exposure error|0.0675|0.0785|
|Routing error|0.043|0.054|
|Language error|0.034|0.0417|

Reward is 1.0 only if every call succeeds, all invariants hold and all twelve ceilings hold. Otherwise it is 0.0. The full verifier has 600 seconds on two CPU cores. Keep total working memory under 3 GiB. There is no accelerator or timing bonus. Make results deterministic and seed any randomness.
