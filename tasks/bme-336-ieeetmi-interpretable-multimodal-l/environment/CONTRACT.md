# Follow-up cine recovery contract

## Scope

Recover a canonical, real, normalized follow-up cine and the scanner pose in each acquired frame. The simulation represents phase-corrected single-channel data. There is no external training set. The same cardiac anatomy is observed across two repeats of each view within the follow-up. The earlier examination is in the desired canonical coordinates, with matched cardiac phase labels. Chamber dimensions, septal position, wall thickness, relative timing of contraction and blood-pool contours can change between visits. Peripheral anatomy is relatively stable. Do not assume that a point on a moving wall stands still throughout the cycle.

One call is one independent synthetic study. No information from other calls may be used. The complete cycle and both views are available offline. There is no causal window. Process all frames, including poor acquisitions. No rejection, imputation from other studies, reordering of outputs or phase relabeling is allowed.

## Entry point and acquisition

The verifier imports `process(data)` from `/workspace/preprocess_reg.py` in Python 3 with `/workspace` on the import path. Implement the two stages there. You can reorganize internals or add helper modules. Keep `operators.py` byte-identical. Only that file and the entry point with its imports participate. The entry point must be deterministic, must leave stdout free for the runner, and must only use the supplied study, installed libraries and local implementation files. No network, test access, inspection of other processes or interaction with verifier files. Diagnostic messages may go to stderr.

Inputs are NumPy arrays in a dictionary. All dimensions are exact. Real inputs are float64. V indexes four-chamber then short-axis, R indexes repeats 0 and 1, and T indexes phases 0 through 9. T=0 denotes the nominal end-diastolic trigger. Frames represent fractions t/10 of a cycle, increasing in acquisition phase, with no duplicated endpoint. The cycle is periodic for cardiac differences. Scanner drift can be discontinuous, including across the cycle boundary. View and repeat poses are independent.

| key | shape | interpretation |
|---|---|---|
| prior | 2,10,48,48 | V,T,y,x archived cine in [0,1] |
| k | 2,2,10,48,48 | V,R,T,ky,kx complex128 acquired Fourier data with zeros for missing rows |
| sampled | 2,2,10,48 | V,R,T,ky Boolean acquisition flag for a complete row, including any faulty reads |
| anchors | 2,3,2 | V,landmark,(x,y) reference triangle in the canonical frame |
| observed | 2,2,3,2 | V,R,landmark,(x,y) noisy scanner positions corresponding to the phase-mean pose applied to the triangle |
| sigma | 2,2,3 | nominal detector uncertainty in pixels per coordinate, positive, with occasional unflagged gross errors |
| roi | 48,48 | common Boolean evaluation disk of radius 20 pixels inclusive |

Array index [y,x] has pixel center (x,y), with (0,0) at upper left, x right and y down. Pixel units apply throughout, with equal spacing in both directions. Center c=(23.5,23.5). Reference triangle order is apex, mitral annulus, tricuspid annulus for four-chamber and inferior hinge, superior hinge, lateral inflection for short-axis. These are pose fiducials with fixed canonical positions, independent of physiological deformation.

For a given frame let (a,b,u,v) denote the canonical-to-scanner map

    S(x,y) = c + [[a,-b],[b,a]] @ ((x,y) - c) + (u,v).

Positive b rotates clockwise on screen when a is positive. True zoom and rotation stay constant within a repeat. Zoom lies in [0.93,1.07], absolute rotation at most 0.28 radians. Translation varies with phase and can include abrupt shifts. The scanner samples the current canonical cine at inverse-mapped scanner pixel centers by bilinear interpolation with zero-valued lattice samples outside the array. No area multiplier applies. The ideal k array is the unshifted orthonormal 2-D DFT of that sampled frame, negative exponent, DC at [0,0], equivalent to NumPy fft2 with norm='ortho'. Acquired rows include independent complex measurement noise. A subset can carry additional phase offsets and linear phase ramps from intershot displacement. Corruption can cluster in time. Sampling can be asymmetric. Unmeasured entries carry no observation. The two repeats share the same underlying follow-up image and intensity units. There are no unknown gain factors.

## Return values and physical validity

Return a pair of real floating NumPy arrays `(pose, delta)`. Scoring uses float64. Every value must be finite.

* `pose[V,R,T,4]` has shape (2,2,10,4) and stores (a,b,u,v). Every returned map must satisfy a >= 0.8, 0.81 <= a²+b² <= 1.21 and max(|u|,|v|) <= 12. This enforces orientation preservation and bounded changes of area. Per-phase estimates are allowed.
* `delta[V,T,y,x]` has shape (2,10,48,48), in normalized intensity units, with |delta| <= 2. It is an additive correction in canonical space. For each study the evaluator computes

      registered = operators.register(data, pose)
      image = registered.mean(axis=1) + delta

  The operator takes the real part of the orthonormal inverse DFT of zero-filled k. For each frame it maps the three canonical anchors by S, fits the scanner-to-canonical similarity to the resulting pairs and inverse-warps the real scanner frame onto the canonical grid. The installed warp's bilinear, constant-zero padding and default range clipping apply. The registered output is zeroed outside roi. Use the supplied operator as the numerical definition. There is no further normalization or clipping. All image values, including outside the disk, must be within [-0.000001,1.000001].

## Scoring

For each study let E be image minus the latent canonical follow-up cine, set to zero outside roi. Each mean below gives equal weight to all included entries. The five losses are lower-is-better.

1. **Pose** in pixels. For each view, repeat and phase, evaluate the Euclidean distance between estimated and true S at c + 14(cos(jπ/4),sin(jπ/4)), j=0,...,7. Average the distances individually capped at 0.5 pixel. This measures subpixel precision. Large motion failures also affect image recovery.
2. **Intensity** is the mean of |E| over both views, all phases and disk pixels.
3. **Boundary** is the mean Euclidean norm of the two forward differences of E, one step right and one step down. Include only origins where the origin and both neighbors are in the disk. No spatial wrap.
4. **Dynamics** is the mean of |E[v,t,y,x] − E[v,(t−1) mod 10,y,x]| on the disk. No difference crosses views.
5. **Joint features** measure change in the paired cine tensor. Concatenate E along time in view order to a 20×48×48 array Z. Define U(n)[i,j] = cos(π(i+0.5)j/n) for i=0,...,n−1 and j=0,...,11, normalizing each column to unit Euclidean norm. Let F(E) denote the mean absolute value over all 12³ coefficients

       C[k,p,q] = sum_{t,y,x} Z[t,y,x] U(20)[t,k] U(48)[y,p] U(48)[x,q].

   Let D be the archived cine minus the latent follow-up cine, zeroed outside the disk. The joint loss is F(E) / (0.03 + F(D)). The floor stabilizes the ratio for near-unchanged anatomy.

The verifier uses ten acquisition groups with ten independent studies each. Each group loss is the arithmetic mean of its study losses. The pooled loss is the mean of group losses. Both limits in every row must hold, using unrounded values with equality accepted. No rankings or tie breaks apply.

| Loss | Pooled maximum | Maximum in each group |
|---|---:|---:|
| Pose | 0.108 | 0.149 |
| Intensity | 0.00945 | 0.01170 |
| Boundary | 0.01700 | 0.02065 |
| Dynamics | 0.00695 | 0.00810 |
| Joint features | 0.294 | 0.332 |

Reward is 1.0 only for a valid complete run meeting all limits, otherwise 0.0. The entire verifier has a 550 second internal deadline on two CPU cores. The platform timeout is 600 seconds. Stay within 3 GiB total memory. Runtime within this limit does not affect the metrics. The single public smoke checks interface only.
