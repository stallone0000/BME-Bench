# Paired pulmonary arterial profile recovery

## Scope and execution

Each call describes one synthetic contrast-enhanced pulmonary arterial tree. Estimate motion and the **pre-blur** fraction of each lumen cross section occupied by clot. The anatomy and clot are fixed between the two passes. This is an offline inverse problem. Both entire passes and the entire tree are available together. There is no time series across cases, no labels at run time and no calibration cohort.

Edit both modules below the literal `# EXTEND BELOW` line, retaining that line and its newline. Replace the supplied implementations. Imports and helper definitions can go below the markers. Additional local Python modules are allowed. The verifier checks the fixed prefixes and `pipeline.py` byte for byte and rejects unchanged stubs. It imports `pipeline.solve` from the workspace in a fresh Python process, repeatedly calling it once per case. Only these two entry points supply estimates.

* `vn_g.register(case)` returns one signed integer array of shape (E,). Each entry is a delayed-pass offset in **stations**, inclusive range −3 to +3.
* `scores.recover(case, shifts)` returns a real floating-point array of shape (E,32) in **reference** order. The pipeline has already shifted and cropped this second input. The supplied shifts are your first output converted to int64. Every occupancy must be finite and in [0,1], including at missing measurements. Exact zeros and ones affect the indices.

Return NumPy arrays. The pipeline uses float64 for scoring. Inputs are read-only. Use only the measurements and graph for this case. Make each answer deterministic and independent of invocation order. Do not change the driver, patch fixed functions or constants, access test files or inspect other processes. No external services or downloads. Python 3, NumPy, SciPy, NetworkX and CPU PyTorch are available.

The budget is 2 CPUs, 3 GiB peak worker RSS (3,145,728 KiB), 540 s wall time for the Python worker including imports, generation and scoring, and 600 s for the entire verification. The public smoke case is a miniature wiring example outside the scored tree-size range.

## Data at the extension points

The dictionaries have the following keys. Indexing is zero-based. Each edge is oriented away from the main trunk, with its samples in proximal-to-distal order. Row order is arbitrary. The pipeline maps vessel features onto graph nodes and fuses transit information with a cardiac blood-pool measurement before either call.

| Key | Shape | Meaning |
|---|---|---|
| parent | E | int64 upstream edge row, or −1 at the unique root. Row i joins node parent[i] to node i |
| level | E | int64 anatomical tier, 1 trunk, 2 mediastinal, 3 lobar, 4 segmental |
| spacing | E | station thickness in mm, constant within each row, 0.6–1.2 |
| radius | E × 2 × W | lumen radius in mm. Pass 0 is the reference geometry for volumetry. Pass 1 is a noisy boundary estimate |
| hu | E × 2 × W | area-mean attenuation in HU. Only these measurements can be missing, represented by NaN |
| ray | E × 2 × W | signed scanner coordinate in mm normal to a family of reconstruction bands, at each stored station |
| blood | E × 2 | estimated unobstructed enhancement in HU **above** a 45 HU clot floor, undisturbed by transient mixing. Positive |
| psf | 2 | axial Gaussian blur standard deviation in stations, one per pass |
| noise | 2 | additive white noise standard deviation in HU for each pass, excluding outliers |

All measurements are float64. The pass axis is always reference first, delayed second. In evaluated trees E is 23–33. The trunk has two branches that together supply five lobar arteries, each with 1–6 segmental children. Each root-to-leaf path spans all four levels in order.

For registration W=40. Reference target j=0,…,31 is at index 4+j, centered at (j+0.5) × spacing mm from the vessel origin. The matching delayed index is 4+j+d, **positive d means a later array index**. Motion is rigid in station coordinates within each of six blocks. All level 1 and 2 vessels form one block. Each lobar vessel and all its descendants form another. All returned offsets in each block must be identical, even if measurements are incomplete. The four guard stations on each side are local continuations, never samples from a neighboring row. The delayed acquisition samples its own anatomical signal after axial blur at index k−d for stored index k, with out-of-range indices clamped to 0 or 39. No periodic extension. For recovery W=32, with `radius`, `hu` and `ray` indexed at the submitted alignment. Other keys do not change.

## Observation envelope

These engineering phantoms model two overlapping coordinate systems. Anatomy moves between acquisitions. A reconstruction artifact is shared across the tree in scanner space and can resemble a persistent filling defect. A different contrast disturbance can affect one vessel in either or both passes. Realizations, nuisance parameters, group membership and sampling frequencies are withheld.

* Each vessel is clear or contains one or two compact casts. Each has roughly linear, possibly unequal shoulders, sometimes a flat core and a peak from 0.14 through 1. Its positive support spans 2–16 stations within the target. In pairs there is at least one patent station between deposits. Burden can cluster within motion blocks. Guard stations contain no clot. There is no inter-vessel blur.
* Reference geometry is tapered with small correlated fluctuations. The delayed wall estimate has a multiplicative calibration change up to 5%, smooth relative distortion of roughly 4% and independent relative noise of roughly 4–7%. Smooth distortion moves with the vessel. Independent readout noise follows sampling even at clamped ends. Radii are positive.
* At anatomical station k the pre-blur mean in HU is `45 + B(k) × (1 − M(k)) × (1 − F(k))`. F is true occupancy, shared by both passes. In each pass, unobstructed enhancement B is the supplied blood estimate times a positive local factor. That factor includes a block and edge offset (combined within ±9%) and smooth, approximately linear or quadratic longitudinal drift of several percent. The fixed fusion computes blood for row i as `transit[i] + max(0, pool + sum over all transit rows)` componentwise. M is transient dilution between 0 and 0.8, zero or a compact interval per pass, potentially crossing a crop boundary or overlapping clot. Its shape and location may differ across passes.
* Each pass blurs its own full 40-station anatomical signal. The axial kernel at integer lag t is proportional to `exp(−t²/(2 × psf²))` for `abs(t) ≤ floor(4 × psf + 0.5)`, zero elsewhere, normalized to unit sum. Use nearest-end continuation. PSF standard deviations span 0.68–1.80 stations. Apply the respiratory displacement to this blurred signal as specified above.
* Stored HU include an **additive** term `g × A(ray)` after resampling. A is a smooth scanner profile in HU common to all edges of that pass. It contains two dark, approximately Gaussian bands with widths around 1–2 mm in standard deviation, depths of tens to about 165 HU each, and weaker bright side lobes. The two acquisitions have related band locations with millimeter-scale shifts and changing amplitudes. Gain g is constant per vessel and pass, in [0.75, 1.25]. Ray coordinates vary approximately linearly along each row in either direction. They describe scanner sampling, with no correspondence constraint between passes. There is no extra shift or blur on this additive term.
* Independent Gaussian noise (standard deviation given by noise, about 11–17 HU), occasional signed streaks of 4–8 noise standard deviations and sporadic NaNs affect the stored measurements. HU are unbounded. One pass of a vessel may have very little usable data. No HU coverage minimum applies to the aligned crop.

Hidden conditions vary the balance of paired shadows, low bolus and mixing, fragmentation with asymmetric resolution, and motion uncertainty with dropout. There is no prescribed reconstruction model, tie-breaking convention for ambiguous estimates or separate prediction of nuisance fields.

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
| V | (absolute ΔV + sum over edges of absolute ΔV_edge)/2 in mL, where V_edge is the contribution of that edge to V |
| I | (absolute ΔQ + (absolute ΔC + absolute ΔP + absolute ΔG)/3)/4 + (mean over edges of absolute change in edge grade)/2 |
| B | Mean absolute first difference of e along each vessel, after adjoining one zero at both ends. Average over E × 33 differences in fraction per station |

Regime 1 has 1,792 trees. Regimes 2, 3 and 4 have 896 each. Average cases equally within each regime, then average regime means equally for the pooled row. All six pooled ceilings and all six ceilings in **each** regime must hold. Comparisons use unrounded values with equality passing.

Additional mandatory checks include the following.

* Both extension suffixes must be nonempty and syntactically valid, and each must differ from its starter after Python AST normalization. Fixed driver and module prefixes including the marker must remain byte-identical. Fixed functions, bindings and grade thresholds must remain intact at import and after evaluation. Supplied indices must agree with the path and grade definitions above within absolute error 1e−12.
* Repeated calls in reverse order must reproduce offsets exactly and fields within absolute error 1e−12. Permuting vessel rows and remapping parent indices must permute outputs correspondingly. Offsets must match exactly and fields within `1e−5 + 1e−5 × abs(original)` elementwise. Inputs must remain unchanged.
* Validity checks include minimum and maximum tree, spacing and PSF sizes, all-patent trees, complete occlusions and severe one-vessel dropout. Across scored cases at least one offset must be nonzero and at least one occupancy positive. Every output must satisfy the type, range, shape, block rigidity and volume constraints.

Reward is 1.0 only if every check and ceiling passes within budget. Any failure, including a runtime error, gives 0.0.

### Acceptance limits

Regime numbers identify test groups only and are never supplied as input.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
| 1 | 0.143 | 0.00524 | 0.000610 | 0.0850 | 0.0252 | 0.00772 |
| 2 | 0.187 | 0.00981 | 0.000797 | 0.178 | 0.0415 | 0.01135 |
| 3 | 0.161 | 0.0134 | 0.00101 | 0.240 | 0.0446 | 0.0171 |
| 4 | 0.252 | 0.01175 | 0.001035 | 0.211 | 0.0478 | 0.0146 |
| Pooled | 0.184 | 0.00980 | 0.000850 | 0.176 | 0.0391 | 0.0124 |
