# Short-axis cine reconstruction contract

## Scope

One call covers a single midventricular short-axis slice at T equally spaced phases of one heartbeat. The acquisition is periodic. Frame t is at t·dt seconds, phase zero is arbitrary, and frame T is frame zero. The last stored frame is a distinct observation. All phases are available together. Recover the blood pool (LV) and the surrounding myocardium (wall). Include papillary structures in the pool. Exclude adjacent cavities, epicardial fat and acquisition replicas. The benchmark uses synthetic MR magnitude cines with hidden continuous surfaces. No source scans, target annotations or patient histories are inputs.

The fixed entry point is `cine.reconstruct(image, labels, confidence, spacing, dt)`. Only the section **after** the line `# === CINE EXTENSION ===` in `component.py` is editable. Both methods must belong to the supplied class. Keep the preamble, all original methods, the marker, driver and prior data unchanged. Additional methods or module-level helpers can follow. Only the resulting component module is submitted. No alternate executable, output file or separate module is consulted.

## Observations and coordinates

| Argument | Type and meaning |
|---|---|
| image | uint8 [T,H,W] display intensities from 0 to 255 |
| labels | uint8 [T,H,W] coarse segmentation with 0 background, 1 LV candidate, 2 wall candidate |
| confidence | float32 [T,2,H,W] independent probabilities in [0,1], channels LV then wall, no background channel |
| spacing | positive float, isotropic in-plane mm per pixel, 1.2 to 2.0 |
| dt | positive float, seconds per phase, 0.04 to 0.11 |

T is 10–18, H and W are 64–192. All arrays share the same unpadded grid and clock. The center of the top left pixel is (row, column) = (0,0). Rows increase down and columns right. There is no spatial wrap, missing frame, rescaling or inter-array registration offset. The labels and probabilities are distinct outputs. Label boundaries need not follow probability thresholds. There is no requirement that probabilities sum to one.

In these midventricular phantoms the blood generally appears brighter than muscle. The exterior immediately around the heart is usually brighter than muscle too. Local contrast can disappear. Expect spatially varying gain, blurred transitions on the order of a pixel, noise, dark intra-cavity structures, motion and nonuniform contraction. The initial interfaces may be off by several pixels with errors correlated over arcs and phases. The target has smooth, star-shaped contours about its candidate's centroid. Anatomically plausible alternatives can pulsate and look similar to the LV. The supplied cardiac priors describe the intended target component statistics. Their agreement is informative over a cycle, though individual phases can favor a mimic. Excess confidence as well as low confidence can arise under domain shift.

## Required methods

`associate(self, frames, spacing, dt)` receives a tuple of T tuples. Each inner tuple contains one to three (cavity, wall) pairs. Each member of the pair is a dictionary produced by the existing processor and driver.

* `component` is the positive component ID within its label and phase. Components are 8-connected in the frame, numbered from 1 by first pixel in row-major order. The exterior is background. Pairs are ordered by cavity ID. The paired wall has the nearest centroid in Euclidean pixels, ties going to the smaller wall ID.
* `center` is the tuple of arithmetic mean row and column over all component pixels, with no rounding. `size` counts these pixels.
* `log_score` is the existing component model's natural log density. `keep` is its Boolean screening decision. Both are observations. All candidates remain available and IDs carry no identity across frames.

Return a NumPy integer array [T] of **zero-based indices** into the respective inner tuples. Exactly one candidate per phase is the target. Its centroid lies within 6 pixels (Euclidean, inclusive) of the latent LV center. Every other candidate lies farther away. A wrong selection at any phase fails the suite.

`delineate(self, image, labels, confidence, centers, spacing, dt)` receives the original arrays and the selected cavity centroids as float64 [T,2] in (row, column) order. Return a NumPy float32 or float64 array [T,2,72] of finite radii in **pixels** about these exact centers. Index 0 is endocardial (inner), 1 epicardial (outer). Ray j has angle 2πj/72, with j=0 pointing right and angles increasing clockwise. The row and column offsets for radius r are r sin(angle) and r cos(angle). Do not duplicate the first ray.

## Hard geometry and execution requirements

At every ray require inner radius at least 3, outer radius at most 33 and outer minus inner at least 1.5 pixels. On each boundary the absolute difference of adjacent radii must be at most 4 pixels, including the last-to-first pair. Each phase's largest outer radius must be at most the smallest distance from its centroid to any of the four lines through the image's outermost pixel centers. These inclusive conditions enforce closed, nested continuous contours with positive wall thickness. There is no allowance for dropping a frame or returning a partial cycle.

Treat all inputs as read-only. Use deterministic computation per cine with no state across cases. Use the installed CPU stack, at most two cores and 3 GiB total memory. No network, external weights, hidden-data access, changes to the driver or evaluation machinery, or reliance on evaluation order. Verification has a 600 s timeout including input generation and scoring. Errors, nonfinite values, interface violations and failed hard checks give reward zero.

## Measurements

Each target surface supplies a continuous intersection radius on each of the same 72 rays about the selected centroid. The same conventions below apply to predicted and target radii. Evaluate in float64. There is no optimization over phase, orientation, scale or translation.

For rasterization, take the radius at any angle by periodic linear interpolation **of radius** between adjacent rays. At each pixel center use its distance to the given centroid. LV contains distances strictly below the inner radius. Wall contains distances at least the inner radius and strictly below the outer radius. The origin belongs to LV. Everything else is background, including outside the image.

1. **LV loss** is the mean over phases of the size of the symmetric difference of predicted and target LV divided by the sum of their pixel counts.
2. **Wall loss** uses the same Dice loss on wall pixels.
3. **Wall surface distance** in mm uses wall pixels with at least one non-wall neighbor among their eight neighbors. For each such pixel measure the Euclidean distance to the nearest surface pixel of the other wall, times spacing. Concatenate both directions within a phase, take the arithmetic mean, then average equally over phases. Both wall interfaces contribute. Equidistant choices have identical cost. Empty predicted or target masks or surfaces are invalid.
4. **Area-rate error** in inverse seconds uses the area A at each phase, defined as π times spacing squared times the arithmetic mean of squared inner radii over the 72 rays. Let D be predicted area minus target area. Take the root mean square over t of (D[(t+1) mod T] − D[t]) divided by dt and by the cycle mean of target A. Use these continuous measurements independently of pixel counts.
5. **Sector thickness error** in mm uses six fixed sectors, sector k containing rays 12k through 12k+11 for k from 0 through 5. For each sector and phase take spacing times the mean outer-minus-inner radius. Report the root mean square of predicted minus target thickness over the 6T measurements.

## Acceptance

The suite has 12 regimes. Eleven contain 36 independent cines each. The highest-variance regime contains 72, with the same weight in the pooled results. Each regime result is the unweighted arithmetic mean of its cine metrics. Each pooled result is the unweighted arithmetic mean of the 12 regime results. Compare without rounding. Reward is 1 only if every hard check passes, every pooled value is at or below its pooled limit, and every regime is at or below every corresponding regime limit. Otherwise reward is 0.

| Metric | Pooled limit | Limit for each regime |
|---|---:|---:|
| LV loss | 0.01355 | 0.0236 |
| Wall loss | 0.0269 | 0.0365 |
| Wall surface distance (mm) | 0.226 | 0.316 |
| Area-rate error (1/s) | 0.128 | 0.201 |
| Sector thickness error (mm) | 0.408 | 0.650 |
