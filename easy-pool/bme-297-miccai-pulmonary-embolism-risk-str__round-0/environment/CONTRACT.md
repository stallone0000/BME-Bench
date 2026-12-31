# Paired pulmonary arterial profile recovery

## Scope and execution

Each call describes one synthetic contrast-enhanced pulmonary arterial tree. Estimate motion and the **pre-blur** fraction of each lumen cross section occupied by clot. The anatomy and clot are fixed between the two passes. This is an offline inverse problem. Both entire passes and the entire tree are available together. There is no time series across cases, no labels at run time and no calibration cohort.

Edit both modules below the literal `# EXTEND BELOW` line, retaining that line and its newline. Replace the supplied implementations. Imports and helper definitions can go below the markers. Additional local Python modules are allowed. The verifier checks the fixed prefixes and `pipeline.py` byte for byte and rejects unchanged stubs. It imports `pipeline.solve` from the workspace in a fresh Python process, repeatedly calling it once per case. Only these two entry points supply estimates.

* `vn_g.register(case)` returns one signed integer array of shape (E,). Each entry is a delayed-pass offset in **stations**, inclusive range −3 to +3.
* `scores.recover(case, shifts)` returns a real floating-point array of shape (E,32) in **reference** order. The pipeline has already shifted and cropped this second input. The supplied shifts are your first output converted to int64. Every occupancy must be finite and in [0,1], including at missing measurements. Exact zeros and ones affect the indices.

Return NumPy arrays. The pipeline uses float64 for scoring. Use the supplied measurements only, treat inputs as read-only, and make each answer deterministic and independent of invocation order. Do not change the driver, patch fixed functions, access test files or inspect other processes. No external services or downloads. Python 3, NumPy, SciPy, NetworkX and CPU PyTorch are available. Budget 2 CPUs, 3 GiB total working memory and 600 s for the whole verification including generation and scoring. The public smoke case only checks connectivity and shapes.

## Data at the extension points

The dictionaries have the following keys. Indexing is zero-based. Each edge is oriented away from the main trunk, with its samples in proximal-to-distal order. Row order is arbitrary. The pipeline maps vessel features onto graph nodes and fuses transit information with a cardiac blood-pool measurement before either call.

| Key | Shape | Meaning |
|---|---|---|
| parent | E | int64 upstream edge row, or −1 at the unique root. Row i joins node parent[i] to node i |
| level | E | int64 anatomical tier, 1 trunk, 2 mediastinal, 3 lobar, 4 segmental |
| spacing | E | station thickness in mm, constant within each row, 0.6–1.2 |
| radius | E × 2 × W | lumen radius in mm. Pass 0 is the reference geometry for volumetry. Pass 1 is a noisy boundary estimate |
| hu | E × 2 × W | area-mean attenuation in HU. Only these measurements can be missing, represented by NaN |
| blood | E × 2 | estimated unobstructed enhancement in HU **above** a 45 HU clot floor, undisturbed by transient mixing. Positive |
| psf | 2 | axial Gaussian blur standard deviation in stations, one per pass |
| noise | 2 | additive white noise standard deviation in HU for each pass, excluding outliers |

All measurements are float64. The pass axis is always reference first, delayed second. In evaluated trees E is 23–33. The trunk has two branches that together supply five lobar arteries, each with 1–6 segmental children. Each root-to-leaf path spans all four levels in order.

For registration W=40. Reference target j=0,…,31 is at index 4+j, centered at (j+0.5) × spacing mm from the vessel origin. The matching delayed index is 4+j+d, **positive d means a later array index**. Motion is rigid in station coordinates within each of six blocks. All level 1 and 2 vessels form one block. Each lobar vessel and all its descendants form another. All returned offsets in each block must be identical, even if measurements are incomplete. The four guard stations on each side are local continuations, never samples from a neighboring row. The full delayed acquisition samples its own blurred signal at index k−d for stored index k, with out-of-range indices clamped to 0 or 39. No periodic extension. For recovery W=32, with both `radius` and `hu` indexed at the submitted alignment. Other keys do not change.

## Observation envelope

The benchmark uses compact synthetic casts in a tapered lumen. A row can be clear or contain a single contiguous defect with roughly linear shoulders and possibly a flat core. Positive support lies inside the 32 stations, typically spans 3–15 samples and can be as short as two. Peaks range from approximately 0.14 up to complete occlusion. There is no inter-vessel blur. Lumen radii have small correlated fluctuations. Delayed radii have a multiplicative calibration change of up to 5% and both smooth and white boundary errors, together typically several percent of vessel caliber.

Without artifacts, attenuation above 45 HU scales with patent area fraction and local blood enhancement. The blood estimate can have regional errors and longitudinal drift of several percent. Transient contrast mixing can suppress enhancement over a contiguous interval by up to about 80%. Its shape can resemble a clot, its location is pass specific and occasional overlap is possible. Contrast loss acts on the patent fraction. The resulting attenuation is blurred along the full 40-station row before the delayed shift. The discrete Gaussian is normalized, truncated at nearest integer to four standard deviations (half rounds up), with nearest-end continuation. Blur spans about 0.68–1.8 stations in standard deviation. Then independent additive Gaussian noise, occasional larger signed streaks and sporadic missing stations affect the stored samples. Noise is not clipped. There is no phase wrap, extrapolation requirement, causal restriction or implied tie-breaking between equally plausible estimates. Submit one field and one motion vector. Hidden conditions change bolus strength, motion, boundary quality, tissue involvement, lesion shape, mixing, drift, resolution and missingness. Parameter combinations and case identities are withheld.

## Scoring

The same definitions apply to the true and submitted fields. Every index and the volume derive from that single field. The verifier uses the supplied tree traversal functions for submitted indices. No independent scalar predictions are accepted.

* Volume V in mL is the sum of fraction × π × reference radius² × spacing / 1000 over all target cells. Every cell has full thickness. Feasible volume is from zero through total lumen volume inclusive (1e−10 mL rounding tolerance).
* Edge obstruction is the largest fraction among its 32 stations. Only the peak value matters for tied maxima.
* Territorial index Q averages one value per segmental leaf. On its path from the trunk, use the first edge whose peak is **strictly greater** than 0.25. If none qualifies use the leaf itself. Its contribution is 0 below 0.25, 0.5 from 0.25 inclusive to 0.75 exclusive and 1 at or above 0.75. A nonterminal peak exactly 0.25 does not stop traversal.
* Anatomical indices C, P and G each average edge grades. The grade is the number of thresholds met or exceeded in [0.000001, 0.25, 0.50, 0.75, 1.00] divided by five. C includes levels 1–3, P includes level 4 and G includes every edge. There is no early stop here.

Let F be the hidden field, H the returned field, e = H − F and Δ denote submitted minus true for a scalar. All absolute values are taken before averaging. Each case contributes six losses.

| Axis | Definition |
|---|---|
| D | Mean absolute offset error over E edges in stations |
| U | Mean of max(−e, 0) over all E × 32 cells, missed occupancy |
| S | Mean H over exactly those cells with F = 0, spill into patent cross sections. This set is always nonempty |
| V | Absolute ΔV in mL |
| I | (absolute ΔQ + (absolute ΔC + absolute ΔP + absolute ΔG)/3)/2 |
| B | Mean absolute first difference of e along each vessel, after adjoining one zero at both ends. Average over E × 33 differences in fraction per station |

Each of 12 regimes has 448 trees. Average cases equally within each regime, then average regime means equally for the pooled row. All six pooled ceilings and all six ceilings in **each** regime must hold. Comparisons use unrounded values with equality passing. Invalid output, broken block rigidity, modified fixed code, unchanged stubs, runtime failure or any missed ceiling gives 0.0. Otherwise reward is 1.0.

### Acceptance limits

Regime numbers identify test groups only and are never supplied as input.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
| 1 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.023 | 0.00334 |
| 2 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.031 | 0.00577 |
| 3 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.028 | 0.00455 |
| 4 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.025 | 0.00412 |
| 5 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.031 | 0.00742 |
| 6 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.028 | 0.0038 |
| 7 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.0318 | 0.00726 |
| 8 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.028 | 0.00526 |
| 9 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.029 | 0.00581 |
| 10 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.0345 | 0.0076 |
| 11 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.027 | 0.00471 |
| 12 | 0.284 | 0.00553 | 0.000706 | 0.18 | 0.035 | 0.00572 |
| Pooled | 0.112 | 0.00354 | 0.000462 | 0.0945 | 0.0254 | 0.00539 |
