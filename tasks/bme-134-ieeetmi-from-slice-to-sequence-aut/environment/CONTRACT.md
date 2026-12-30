# Axial instance measurement

## Imaging domain

Each volume is an independent reconstructed CT phantom. Slices arrive inferior to superior with consecutive zero-based indices z. Image arrays have shape (H,W), indexed [y,x]. Each pixel center is (x+0.5,y+0.5). The origin is the lower-index outer corner. The slab for z is [z,z+1). The spacing tuple is (p,p,d) in mm per pixel or slab, with p in [0.6,0.9] and d in [1,4]. Coordinates increase with array indices. Geometry is always in native pixel units. There is no registration or resampling implicit in the scores.

The tests use 18 planes of 120 by 144 pixels. Intensities are float32 HU clipped to [-200,300]. Objects lie inside the field. Each target is a compact oblique ellipsoidal soft-tissue focus with 3 to 9 visible sections, all scored, including at volume boundaries. The physical full equatorial widths along x and y are approximately 6–11 mm. For a node with L sampled slabs, section i is at i−(L−1)/2 plus a common phase relative to the equator in slab units for i=0,…,L−1. The pole separation is L slabs and the phase magnitude is at most a quarter slab. In-plane semiextents vary by up to 1.5% independently about the ideal profile before projection. The center follows an oblique line in patient coordinates. Patient displacement adds an unknown, slice-dependent translation shared by the structures, including abrupt changes. Vessel mimics can have similar contrast and caliber with little taper along z. Neighboring nodes can abut laterally or follow each other immediately along z.

Truth is the tight axis-aligned enclosing rectangle of the continuous, unblurred section ellipse in the acquired frame. It includes boundaries obscured by neighbors. In particular, a rotated ellipse's x and y half-extents are its projections onto those axes. The normalized elliptical radius r is zero at the center and one at the ideal boundary, varying linearly along each ray. For half-extents a,b the edge spread is a Gaussian CDF at signed inward distance (1−r)√(ab) with standard deviation `blur` in pixels (0.65–1.3). Pixel samples use center values. Coincident enhancements take the larger value. The enhancement of an object centered at (cx,cy) is zero beyond the square of pixel indices within 16 inclusive of (floor(cx),floor(cy)) along both axes. The square is intersected with the field without padding. Enhancement is roughly 30–80 HU above a locally varying soft-tissue background with partial-volume attenuation at the poles, correlated texture, streaks and additive noise. The reconstructed background includes additive bands constant along rows or columns, with changing phase, spatial periods of roughly 7–20 pixels and peak deviations of several HU, plus random line offsets. Additional oblique streaks can occur. Independent pixel noise has standard deviation approximately 3–5 HU. No masks, exact local contrast or nuisance terms are supplied.

Every regime contains two volumes from each acquisition range below. Each volume has six target nodes and two long tubular mimics. The table gives native pitch, edge spread, independent pixel noise standard deviation and nominal enhancement before pole attenuation. Pitch and blur are constant throughout a volume. Enhancement varies by object and falls to 78–100% of nominal according to the sampled section scale. Every regime includes shared motion with both jitter and steps. Slab thickness, obliquity, close encounters, scan endpoints, interference and proposal quality vary across regimes.

| Pitch (mm) | Blur (pixels) | Noise (HU) | Enhancement (HU) |
|---|---|---|---|
| 0.61–0.65 | 0.79–0.85 | 3.2 | 70–78 |
| 0.71–0.75 | 0.89–0.95 | 3.8 | 57–65 |
| 0.74–0.78 | 0.92–0.98 | 3.7 | 46–54 |
| 0.82–0.86 | 1.07–1.13 | 4.1 | 62–70 |

The simulated encoder has localization and scale errors, confidence noise, duplicates and background responses. It can miss interior sections. End sections have proposals. There is no promise of object order or of unique or reliable maxima. The order of the actual arrays presented by the core is authoritative. No truth identity is encoded in the proposals.

## Submission boundary

Use Python 3 with installed CPU packages. Only edit below the literal marker line in each designated module. Keep the marker and all preceding bytes intact. Use those two files for any helpers. The verifier checks the protected prefixes and all of `box_ops.py`. Preserve all fixed definitions, imports and runtime state. No replacement of the driver, monkeypatching, file or process I/O, inspection of caller state, external data, caches across volumes, or dependence on case order, seeds or the test implementation. The verifier invokes the fixed loop with PyTorch inference mode, one numerical thread and seed zero. Keep the callbacks deterministic, using only their arguments and fixed constants. Returned arrays are converted by the core. Do not mutate the inputs.

### `decoder.py` — `refine(hu, anchors, context, spacing, blur)`

This head sees only the current image and model inputs. N rows are already in decoder order. There are up to 40 fresh proposals per plane and up to 48 propagated rows. Every test slice has at least one fresh proposal. The driver skips entirely empty slices when no tracks are live. No neighboring HU image or padding is provided.

* `hu` is the current (H,W) image. `anchors` is float32 (N,4) in (cx,cy,width,height) pixels. Centers and widths are continuous. These are aligned hypotheses, including propagated ones, and may extend outside the image.
* `context` is float32 (N,10). Column 0 is the incoming score. The next nine columns are HU sampled at offsets relative to each anchor center. The x offsets are −0.4, 0, 0.4 times width, each with y offsets −0.4, 0, 0.4 times height in that order. Interpolation is bilinear on pixel centers with nearest border extension. The protected decoder prevents fresh attention rows from reading the live tracks. Keep refinement independent of past calls.
* Return a finite real (N,5) array in the same order with (cx,cy,width,height,score), absolute values at most 100000. Scores are your confidence estimates. All rows go through the fixed normalized box transform, including unused hypotheses. Each of the first four values is divided by its corresponding image dimension, limited to [0,1], then passed through the protected inverse sigmoid and sigmoid in float32. The protected transform uses log(max(u,1e−5)/max(1−u,1e−5)) for a clamped component u. Use the resulting corner coordinates supplied to association as the actual section measurements. No automatic corner clipping occurs.

### `evaluation_hook.py` — `associate(old, rows, affinity, spacing)`

Link decisions are irrevocable at the end of the current plane. `old` is a list of T live histories through z−1, empty at the start of a volume. A history is a float64 (L,6) array with rows (z,x0,y0,x1,y1,score) in increasing z. All rectangles use half-open [x0,x1) × [y0,y1) intervals. `rows` is float64 (N,5) with (x0,y0,x1,y1,score) from the current head. The first T correspond one-to-one to `old`. All subsequent rows are fresh. `affinity` is a float32 (T,N) matrix of model similarity scores from previous to current queries, larger indicating greater similarity. It imposes no hard cutoff.

Return an integer vector of length N. For row k, −2 discards it. For a fresh row, −1 starts a new object and i in [0,T) continues old object i. For a propagated row k the only allowed continuation is k. A predecessor can be used at most once. At most 48 rows may survive. A retained box must have strictly positive sides within [0,W] × [0,H] and score in [0,1]. Surviving rows in current row order supply the next plane's live queries, points and histories. The core allocates sequential positive IDs at birth in row order. Every unused predecessor ends immediately. Gaps, resurrection, branching, relabeling, and lookahead are forbidden.

### `evaluation_hook.py` — `finish(history, spacing, series)`

After the last slice all tracks close. The core calls this once per provisional ID in birth order. The tuple `series` contains all provisional histories in birth order including this one. All arguments reflect original decisions before finalization. Return None to reject the entire track or a finite float64-compatible (L,4) array of its final corners in history order. Each coordinate may change by at most 2 pixels inclusive. No changes to plane support, IDs or ordering are possible. There must be at least two planes per accepted track. Final boxes must still lie inside the field with positive area. No two final boxes on a plane may have 2D IoU greater than 0.85. Violations of any structural condition fail the run.

## Scoring

The suite has 12 regimes with 8 volumes each. The grader uses float64 arithmetic. For each volume, the 3D box of an identity spans the extrema of its planar rectangles and extends from the lower face of its first slab to the upper face of its last slab. IoU is intersection measure divided by union measure, with zero intersection for touching faces. Sort truth–prediction pairs with 3D box IoU strictly greater than 0.1 by decreasing IoU, then increasing truth ID (annotation order), then increasing prediction ID. Accept each pair whose two identities are still unused. Unused truths are misses and unused predictions are false positives. Matching uses the entire volume, never a separate assignment on each plane.

For a matched pair, a common plane is one present in both sequences. Let G and P be the truth and predicted rectangles there, I their intersection area and e the four predicted corners minus the four true corners in (x0,y0,x1,y1) order, multiplied by p to give mm. Define section and transition losses as follows.

* **Missed area** averages 1 − I/area(G) over all truth sections. Use loss 1 if unmatched or outside the matched prediction's support.
* **Excess area** averages 1 − I/area(P) over all predicted sections. Use loss 1 if unmatched or outside the matched truth's support.
* **Center** averages the Euclidean distance between rectangle centers in mm over common planes.
* **Diameter** averages (|e₂−e₀| + |e₃−e₁|)/2 in mm over common planes. Subscripts start at zero.
* **Boundary change** averages the mean absolute value of the four components of e(z+1)−e(z) in mm over all consecutive common-plane pairs within a match. This measures change per acquired step without division by d.
* **Center displacement error** averages the Euclidean norm of the difference between predicted and true center displacements from z to z+1 over the same consecutive pairs. Divide each norm in mm by that volume’s edge spread in mm (`p × blur`) before averaging. Both centers are measured in the acquired frame. No motion compensation or division by slab thickness is applied during grading.

Each mean pools individual observations across the relevant set of volumes. There is no per-object or per-scan averaging. Empty denominators fail. All six losses must meet both columns of the table with unrounded values. Equality passes.

| Loss | Pooled maximum | Maximum in **each** regime |
|---|---:|---:|
| Missed area | 0.014 | 0.0158 |
| Excess area | 0.0081 | 0.0100 |
| Center (mm) | 0.032 | 0.0408 |
| Diameter (mm) | 0.054 | 0.0578 |
| Boundary change (mm) | 0.0345 | 0.038 |
| Center displacement error (edge spread units) | 0.041 | 0.04895 |

In every regime and overall, the numbers of misses and false positives must **each** be at most 5% of the number of truth objects. There is no credit for partial completion. A crash, invalid output, or timeout scores zero. The inference subprocess has 480 seconds for all 96 volumes, within a 600 second verifier budget. Keep total memory under 3 GiB. No GPU is available.
