# Thoracic residual registration

## Interface

Work in `/workspace`. Implement `Registration.refine(self, data, pull, push)` in `networks.py`. Leave the file byte-identical up to (excluding) the indentation of `def refine`, and leave `backbone.py`, `layers.py` and `parameters.f32` unchanged. The verifier checks these bytes and requires a change in `networks.py`. You may add methods, imports below that point and local helper modules. An external registration entry point is ignored. The class is constructed with the spatial shape and put in eval mode. The hook runs with gradients available and may use the instance operators.

One call receives one independent, static pair. The pair is approximately rigidly aligned. There is no temporal axis or causal window. Each channel is a complete volume, available simultaneously. Use only this pair, its provided estimates, the local model and deterministic computation. No cross-case fitting, data lookup, external processes, evaluation code access, file-based answers or changes to the service. Keep the inputs and model unchanged. A single Python worker reuses the instance. Use CPU only, at most two threads and 3 GiB total memory including service overhead. The end-to-end verification limit is 600 seconds.

All inputs and both outputs are dense CPU `torch.float32`. Shapes use order (batch, channel, X, Y, Z). All spatial sizes are 32 in evaluation and 16 in the shape-only smoke test. Voxel centers are at integer indices starting with (0,0,0), the common physical origin. Each increasing axis advances 10 mm toward patient left, posterior and superior respectively. Displacement and velocity components follow the **same X,Y,Z order**, in voxels, with unit integration time per velocity.

* `data` is (1,4,X,Y,Z). In order, the channels are moving CT, fixed CT, moving lesion mask, fixed lesion mask. Both CT channels are clip((HU+1000)/2000,0,1). Masks are binary native-grid samples. The lesions occur independently in the two patients, even if their projected extents overlap.
* `pull` and `push` are each (1,3,X,Y,Z). They are the frozen recurrent model's current displacement fields. At fixed index p, the moving sample is at p+pull(p). At moving index q, the estimated fixed sample is at q+push(q). Interpolation and integration make the reverse approximate.
* Return a Python tuple of **two** finite velocity tensors, each with the same shape as pull. Every component must be in [-10,10]. Both are residual updates on the fixed grid. The service replays them in tuple order from the original estimates using `Registration.advance`. No absolute coordinates, inverse field, warped image or metric is accepted in their place.

The implementation of `forward` and `advance` defines the service numerics. Each increment uses seven squarings. For the corresponding coordinate transforms, the positive increment acts before the current fixed-to-moving transform and the negative increment acts after the current moving-to-fixed transform. Sampling is trilinear at voxel centers with coordinates clamped to the nearest border point (corners aligned). There is no cropping or wraparound. The initial estimates and replay use float32. Scoring converts final fields to float64. No intermediate field is scored.

## Evaluation population

Twelve hidden regimes each include two independently generated thoracic pairs. Scans include chest wall, bilateral lungs, cardiac and tubular structures, patterned parenchyma and separate masses. Variation includes residual rotation and translation, asymmetric stretch, smooth focal deformation, anatomy and lesion geometry, gain and spatial bias, partial volume, slice blur, noise and streaks. There are no supplied correspondences or normal-tissue labels. A latent healthy anatomy in common material coordinates defines a counterfactual reference even near disease. Normalized CT intensity alone need not agree at corresponding voxels.

## Definitions

Let f and b be the final pull and push. Hidden ground truth comprises the healthy fixed-to-moving displacement r in voxels, native healthy soft lung occupancies Lm,Lf in [0,1] and a nonnegative fixed tubular/cord tissue response T (including major vessels and airway). These labels are sampled before lesion insertion. Write W(A,u)(p) for trilinear sampling of A at p+u(p) with border replication. Let dm,df be Euclidean distances in voxels to the closest positive center in each native lesion mask. Only distances matter in a tie. Define

* d = min(df, W(dm,r)) pointwise.
* H includes centers with every index from 2 through 29 inclusive and d > 1.
* R is H intersected with (Lf > 0.15 or T > 0.15).
* V is H intersected with T > 0.18.
* S is H intersected with d <= 3.25.
* C is R excluding S.

All evaluation regions and lesions are nonempty. `mean_A` is the arithmetic mean over centers in A with equal weight. Vector norms are Euclidean. Matrix norms are Frobenius. Differences use voxel coordinates. For any displacement u define J(u) as the derivative matrix of p+u(p), output component by row and input axis by column. Use centered first differences divided by two in the interior and first-order one-sided differences at the outermost centers. All sides of the lattice are included in safety checks.

## Acceptance

Each pair yields six errors. Lower is better on every axis.

1. Normal anatomy error is mean_R of 10 times the norm of f-r, in mm.
2. Tubular error is the same mean over V.
3. Perilesional error is the same mean over S.
4. Lung error is 1 − 2 sum(A Lf) / sum(A² + Lf²), where A = W(Lm,f). Use the full lattice.
5. For each of (f,fixed lesion) and (b,moving lesion), take the mean over the indicated native positive mask of |det J − 1| + 0.5 ‖JᵀJ − I‖. Lesion distortion is the arithmetic mean of these two numbers.
6. Bending is mean_C of the norm of the 3 by 3 matrix whose column i is f(p+e_i) + f(p−e_i) − 2 f(p), with e_i the positive unit step of axis i. Use unscaled voxel units and include neighbors outside C.

Average each error over the two pairs in each regime. Average the twelve resulting vectors with equal weights for the pooled result. Both columns of limits apply independently, with inclusive comparisons and no rounding.

| Error | Pooled maximum | Maximum in every regime |
|---|---:|---:|
| Normal anatomy (mm) | 3.12 | 3.70 |
| Tubular (mm) | 2.53 | 3.18 |
| Perilesional (mm) | 4.75 | 5.95 |
| Lung | 0.00335 | 0.00430 |
| Lesion distortion | 0.0142 | 0.0220 |
| Bending | 0.0596 | 0.0810 |

Every individual pair must also satisfy all of the following.

* Every determinant in both directions must be in [0.15,3.2].
* Each of the two separate native lesion distortion means must be <= 0.045.
* Full-volume binary lung Dice must be >= 0.80. Threshold A and Lf at >= 0.5 and count twice the intersection divided by the sum of the two positive counts.

Reward is 1.0 only for successful integration, valid outputs and all pooled, regime and individual checks passing. Any failure earns 0.0. The smoke fixture checks only the Python interface.
