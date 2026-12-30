# Retinal contour client contract

## Execution and data boundary

This is a single adaptation round on synthetic, registered fundus crops. Only a site's own batch and a model broadcast are available at the client. Each call pair is independent. The entire current batch is available at once. There is no time axis, next frame, previous patient state or access to a different site's images. Never retain data between calls. Treat the input arrays and returned gates during refinement as read-only. Use deterministic CPU computation. All computations and imports must work offline under Python 3 in the supplied environment, with one numerical thread. Keep the entire verification run below 3 GiB. The verifier timeout is 600 seconds.

Extend `decoder.py`. Additional local Python modules are allowed. Only these two functions are called, once each in the following order for each batch.

* `calibrate(case)` returns `W`, a NumPy float64 array of shape (2,2,13).
* `refine(case, W)` returns `D`, a NumPy float64 array of shape (N,A,2).

Outputs must be finite ordinary ndarrays. The same Python process can serve many batches. Leave `context.py` byte-for-byte intact. The verifier uses it to produce the broadcast and features. No file, subprocess, network, evaluation data, call order or other side channel may be used to obtain information about other batches, targets or scoring. Do not modify the verifier or its runtime.

## Geometry and inputs

`case` is a dictionary of NumPy arrays. Scored batches have N=8 eyes, A=96 angular sectors and R=64 samples per ray. The small interface example has N=1, A=16, R=32. Eye index n has no ordering significance. The common crop center is the radial origin in detector pixels. Sector a is centered at angle 2πa/A from image right, increasing clockwise with image y down. Its interval is left closed, right open, of width 2π/A, modulo 2π. Ray sample q is at r=q+0.5 pixels. Indices start at zero. Angles wrap. The radial field ends at 0 and R, with no observations or scored padding outside. Each contour is a continuous-valued radius constant within a sector. Membership means r strictly less than the radius. Region j=0 denotes the entire disc including the cup, j=1 the cup. Head h=0 is primary, h=1 secondary. All arrays are float64 except labels.

| Key | Shape | Meaning |
|---|---|---|
| image | N,A,R,3 | Three linear detector channels, dimensionless contrast, signed and unclipped |
| mixing | 3,3 | Nonsingular site spectral response, rows detector channels, columns disc, cup, vascular contrast |
| sigma | 2 | Radial standard deviations of edge spread in pixels, disc then cup |
| labels | N,A,2,R | int8, −1 unobserved, 0 exterior, 1 interior, at least one observation per batch |
| x | N,A,13 | Frozen feature vectors at the aligned rays |
| base | N,A,2 | Shared coarse radii before either head, in pixels |
| local | 2,2,13 | Site checkpoint coefficients in pixels, indexed h,j,k |
| remote | 2,2,13 | Corresponding server endpoints in the same order and units |

The broadcast contains a population estimate and an estimate specific to this site. The fixed feature block uses site, common and annotation context. Its first five coordinates are 1, sin θ, cos θ, sin 2θ, cos 2θ. The other eight come from the supplied convolution and attention layers. Context pooling uses nonoverlapping blocks of four rays by eight radial samples, starting at index zero on each axis. Convolutions have zero padding as in the module. Features are already aligned and expanded to ray resolution. No resampling of supplied features is implicit.

## Acquisition family

The target surfaces are smooth, eccentric and star-shaped. Small local changes in cup radius are possible. The site batch shares the spectral response, blur and checkpoint coefficients. In the latent image, an isolated unit step at true radius T has intensity Φ((T−r)/sigma[j]) with Φ the standard normal CDF. The first two latent channels follow the respective steps. There may be a broad bright crescent outside the disc, centered roughly four pixels beyond the boundary with width about two pixels (standard deviation). Vessels contribute dark curved traces to the third channel. A common spatially variable positive gain includes sector attenuation. Each latent channel also has its own smooth additive field and correlated texture. Detector contrast is the matrix product of `mixing` with this latent column vector, plus sensor noise. Gain, fields, vessels, geometry and noise realizations are unknown. No intensity normalization or quantization is implied.

The checkpoint can have site-wide coefficient errors in the supplied feature coordinates, separate radius offsets per eye and region, and residual registration distortion. The latter is common to both regions of an eye and varies at one and two cycles per revolution. There is also small unstructured subpixel error. Neither endpoint is guaranteed to be correct. Weak labels include points, partial strokes and filled support. They are reliable at the margin specified below. No unobserved pixel is a negative annotation.

## Calibration acceptance

The following defines the scored objective. No particular optimizer is required. Each gate must lie in [0,1] inclusive. For any candidate gates G let V[h,n,a,j] be the radius given by the supplied `personalize` operation on (local, remote, G), with the resulting row h,j dotted against x[n,a] and added to base[n,a,j]. There is no clipping, rounding or further bias. The corresponding logit at sample q is Z=(V−r)/1.25.

For the calibration target only, the two foreground probabilities are the sigmoid of Z at all-one gates. A missing annotation has target one exactly when 0.78 times the primary probability plus 0.22 times the secondary probability exceeds 0.5, with ties assigned zero. Observed annotations always override this target. Targets Y are fixed during scoring and identical for both heads.

Let M=N·A·2 and L be the total count of observed entries in labels. Each observed entry has weight 1/L and every missing entry has weight 0.055/M. The scalar cost F(G) is the sum of three terms.

* Half the sum over h,n,a,j,q of the entry weight times `log(1+exp(Z)) − Y·Z` (the weight multiplies the entire binary loss).
* 0.012 times the **sum** over all gate entries of (G−0.60)².
* 0.02 times the **mean** over n,a,j of (V[0]−V[1])².

The maximum absolute entry of `W − clip(W − gradient F(W), 0, 1)` must be at most 0.00001 for every batch. Here the gradient is with respect to all gate entries and clip is elementwise. Float64 scoring uses the unrounded inputs.

## Corrected segmentation and hard constraints

With V evaluated at the returned W, the final radius P is `0.78 V[0] + 0.22 V[1] + D`. D is in pixels, positive outward. This combination uses radii. No implicit projection or label repair follows. Each radius must be in [1,R−1]. In every sector the disc radius must exceed or equal the cup radius plus 2 pixels. Every interior mark requires P≥r+0.05 and every exterior mark requires P≤r−0.05 for its own region. These geometric inequalities alone have a 1e−8 pixel numerical tolerance. A missing contour, disconnected island or hole cannot be encoded.

## Scoring

For each eye separately, T is the hidden continuous reference and E=P−T. All five costs are smaller-is-better. The first two are one minus area Dice for the sector masks. Evaluate them analytically with no Cartesian rasterization.

* Disc and cup costs, separately for each j, are `sum_a |P²−T²| / sum_a (P²+T²)`.
* Boundary tail is the 95th percentile of all 2A absolute errors pooled within the eye. For sorted zero-based data use linear interpolation at index 0.95(2A−1).
* Rim error is the square root of the mean over a of (E[a,0]−E[a,1])².
* Displacement is the square root of the mean over a,j of D².

There are twelve acquisition regimes. Each has two independently sampled federations of five sites. The regime score is the unweighted arithmetic mean of its 80 eye scores. The pooled score is the unweighted arithmetic mean of the twelve regime scores. Both limits in every row must hold, inclusively, before rounding. The second limit applies independently to every regime.

| Cost | Pooled maximum | Any regime maximum |
|---|---:|---:|
| Disc Dice loss | 0.00240 | 0.00312 |
| Cup Dice loss | 0.00465 | 0.00673 |
| Boundary tail (px) | 0.225 | 0.301 |
| Rim error (px) | 0.120 | 0.160 |
| Displacement (px) | 1.685 | 1.760 |

Reward is 1.0 only if the interface, frozen module, calibration, geometric constraints and all cost limits pass. Otherwise it is 0.0. The public smoke check verifies only import, shape, dtype and finiteness.
