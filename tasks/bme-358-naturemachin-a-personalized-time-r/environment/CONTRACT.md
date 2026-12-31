# Motion recovery contract

## Call and workspace

Edit the part of `model.py` **after** the line `# === INVERSE ===`. Implement `infer(net, c, y)` there. Extra Python helpers in the workspace are allowed. Keep the entire prefix including that line and newline, and `atlas.npz`, byte-identical. The fixed entry point is `net = model.load()` followed by `z, d = net.recover(c, y)` once per beat. A separate program has no entry point. The supplied decoder is used again independently to construct the scored surfaces.

One CPU process loads the model in evaluation mode with frozen parameters and one thread per PyTorch intra-op or BLAS call. Calls are independent, with the same net reused. Treat net and inputs as read-only. Do not rely on order, retain subject data between calls, access evaluation files, change the runtime or write to stdout. Use deterministic computation. The full 384 calls share a 560 s subprocess timeout within a 600 s verifier budget. Use at most two CPUs and keep total peak below 3 GiB, including grading. The smoke call is deliberately sparse and checks only interface behavior.

All inputs are NumPy float64 arrays. Return a pair of finite NumPy float32 or float64 arrays. No batch dimension in this interface.

|Variable|Shape|Meaning|
|---|---|---|
|c|4|Age in years, binary sex indicator (0 female, 1 male), weight in kg, height in cm. Adult phantom range 40–76, 0 or 1, 54–97, 154–186.|
|y|24 × 260 × 3|Scanner-space observations in mm. Missing vertices have all three coordinates NaN. Every finite triple is a candidate track, including possible errors.|
|z|7|Personal code with each entry in [−2,2].|
|d|24 × 260 × 3|Deviation from the personal reference in heart-space mm. Each Cartesian component in [−15,15], including unobserved points.|

For a code and attributes, the reference B is the first mesh sequence in the first return value of `net.generate_one(Z,C)`. Z and C are CPU float32 tensors with shapes (1,7) and (1,4), containing the supplied values in the indicated order. The decoder also accepts matching larger batches. Use raw physical attributes. Scaling and latent padding are internal. The evaluator converts B and d to float64, then forms X = B + d. A solution must recover both X and its decomposition. Ground truth B* uses the same decoder with hidden coordinates drawn around zero at unit scale and clipped within [−1.65,1.65]. Ground truth X* = B* + d*.

## Geometry and time

The heart frame is right handed. Its origin and scale are those of the decoder, with +z from apex toward base. No rigid alignment, recentering, reflection, scale fitting, cyclic shift or nearest-neighbor reassignment is applied in scoring. Vertex indices are material correspondences through time. Indices 0–129 bound the cavity and 130–259 bound the outer surface. Subtract 130 on the latter to get corresponding inner indices. On each surface the local indices 0 and 129 close the apical and basal ends. Index 1 + 16i + j lies on ring i = 0,…,7 from apex to base, at sector j = 0,…,15. The template sector origin is +x with angles advancing toward +y by 2π/16. The sector seam wraps. Rings terminate at the poles. Use exactly the two outward triangle lists in `model.surface()[-1]` (global zero-based indices, inner then outer). No extrapolated rings, added caps or duplicate vertices enter the metrics.

All 24 frames are available together. Frame t = 0,…,23 represents phase t/24 of one beat starting at nominal end diastole, with no duplicate endpoint. Sampling is synchronous for both surfaces and all slices. The last increment returns to frame zero. Timing differences within the beat are part of the signal. Units for motion are mm per frame. There is no causal restriction, frame padding, resampling, or excluded interval.

## Observation domain

The clean reference represents a regular contraction with subject-dependent size, wall thickness, ellipticity, shortening, twist and timing. The deviation includes a smooth diffuse component (order 0.1 mm per coordinate) and a localized weakening of inward motion. Expect a single contiguous main region with several mm of outward displacement near mid-beat, accompanied by signed circumferential and longitudinal motion. Its extent is several adjacent rings, sectors and frames. Its position, extent, orientation and peak timing vary. The pulse can be asymmetric and peak at different times across the region. Both surfaces participate with a weaker outer response. The poles have zero true deviation. The region can cross the angular seam or be largely occluded. Regions used for scoring come from clean displacement magnitudes, never observation masks.

In scanner space there is a common time-dependent 3D translation and additional in-plane (x,y) offsets per ring and frame shared across surfaces. Stack offsets can persist and jump during the cycle. The poles have the common translation only. There is no scanner rotation or scale change. Shifts are typically several mm. Finite measurements include sub-mm coordinate noise, sparse larger errors and coherent multi-frame false tracks affecting sectors of one boundary. Errors have unbounded tails. Missing data combine individual losses, angular shadows moving across both surfaces, and bursts of missing slices. No annotations identify the failure modes. Recover all frames and vertices in the original heart frame.

## Acceptance

All norms below are Cartesian Euclidean norms. In one beat let E = X − X*, D = d − d*. For any selected frame-vertex pairs, RMS means the square root of the arithmetic mean of squared vector norms over those pairs. Include both surfaces and both poles, weighting all selected pairs equally. Every scored beat has both focal and quiet samples.

For a surface with oriented triangles (a,b,c) using position vectors, V is the signed sum of a · (b × c) over its faces divided by 6000, in mL. Evaluate the inner and outer enclosed volumes separately.

|Error per beat|Pooled maximum|Each regime maximum|
|---|---:|---:|
|Geometry, RMS(E) in mm|0.231|0.257|
|Focal, RMS(D) where ‖d*‖ ≥ 2 mm|0.595|0.820|
|Quiet, RMS(D) where ‖d*‖ ≤ 0.4 mm|0.182|0.194|
|Motion, RMS(E[(t+1) mod 24] − E[t]) in mm/frame|0.072|0.076|
|Volume, mean absolute difference of V(X) and V(X*) across all 48 frame-surface pairs in mL|0.586|0.745|

The evaluator compares squared magnitudes against 4 and 0.16 for the two masks. Compute each beat first, then arithmetic means across 32 beats within each of 12 regimes. The pooled score is the arithmetic mean of those 12 means for each column of errors. Equality passes each maximum. No rounding, tolerance, rank selection or tie-breaking is used.

Every frame also has four strict requirements.

* For every face on either surface the dot product of its cross product (b−a) × (c−a) in X with the corresponding cross product in B must be positive.
* For each matched pair, including poles, the outer-minus-inner vector in X must have positive dot product with its counterpart in B.
* The cavity volume must be positive.
* Outer volume must exceed cavity volume.

These comparisons use the submitted personal reference B. Zero fails. Any invalid output, exception, timeout, fixed-file mismatch, geometry violation or exceeded maximum gives reward 0.0. Passing everything gives 1.0.
