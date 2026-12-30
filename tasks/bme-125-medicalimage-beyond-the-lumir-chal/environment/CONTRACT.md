# Registration engine contract

## Execution

Work in `/workspace`. The verifier imports `geometry.SpatialTransformer` and `registration.VecInt` from there under Python 3. Keep the two module and class names. Repair the former and implement the latter's `estimate` method. Preserve the existing `VecInt.__init__` and `VecInt.forward` integration behavior. Local helper modules are allowed. No command line, training set, pretrained weights, network, or GPU is supplied or needed.

Use the installed Python packages and ordinary readable files in the workspace. The numerical worker runs under a separate unprivileged account in a temporary directory with `/workspace` on the import path, isolated Python mode and one numerical library thread by default. Keep your files readable by that account. Do not depend on a specific working directory, root privileges, or extra environment settings. Use only the supplied tensors and spacing as case data. Do not access the verifier, other cases, logs or hidden annotations, change the harness, or retain case state. Results must be deterministic. A repeated pair must return exactly equal velocity and displacement tensors. The entire verifier has 600 s on two CPU cores. Keep combined peak memory below 3 GiB. There is no speed ranking.

## Spatial operator

On a grid of shape `(D,H,W)`, integer triples are voxel centers in array order, origin at the first center. Coordinates increase with array indices. `SpatialTransformer(size)(src, flow)` must produce a pull of `src` at centers displaced by `flow`. Source tensors have shape `[B,C,D,H,W]`, flows have shape `[B,3,D,H,W]` in **voxels**, and outputs match the source. Channel 0 displaces D, channel 1 displaces H, and channel 2 displaces W. The default mode is trilinear, including for vector sources. Values outside the grid use constant extension of the nearest face, edge or corner along the outlying axes. Batches are independent.

Preserve PyTorch gradients with respect to both arguments. The numerical checks cover pulls, derivatives of weighted output sums, and `VecInt(size,n)(flow)` at n in {0,3,7}. They use CPU float32 and float64 with matching module dtype, B in 1–2, C in 1–4, spatial lengths 7–56, and subvoxel offsets including out-of-bounds sampling. Derivative probes avoid exact interpolation knots. Numerical comparisons require elementwise absolute error at most `tol * (1 + abs(reference))`, with tol 0.00005 for float32 and 0.000000001 for float64. Do not modify inputs.

## Image pair and output

The entry point is `VecInt((D,H,W),7).estimate(fixed, moving, spacing)`. Each image is a finite CPU torch.float32 tensor of shape `[1,1,D,H,W]`. The spacing tuple contains three Python floats in mm per voxel in that same axis order. Both images have identical geometry. The output must be a finite CPU torch.float32 tensor of shape `[1,3,D,H,W]` representing a stationary velocity in **mm per unit time**. Its positive time-one map takes a fixed coordinate to the corresponding moving coordinate, so it pulls moving intensities onto the fixed grid.

The verifier converts each component to voxel units using its spacing. It passes the positive and negative velocities together as a batch through the supplied seven-step integrator, checks both displacement fields against independent integration with the specified spatial semantics and float32 tolerance, then evaluates the resulting fields. Both directions must be finite and have shape `[3,D,H,W]` each. No direct field or warped image submission is accepted.

The hidden suite consists of 12 deterministic pairs of skull-stripped brain MRI phantoms. Spatial lengths are 32–56, spacing is 3–6 mm and intensities are in [0,4] with zero background. These are coarsely aligned images with residual pose and smooth nonrigid anatomical differences. Within a pair the sequence type is shared. Tissue contrast, anatomy and acquisition quality vary across pairs. Intensity scaling, bias, sampling blur, noise, artifacts and focal intensity changes may differ between scans. There are no known correspondences in the input. The hidden annotations consist of material maps, bilateral tissue and structure labels and landmarks. The tiny interface fixture is outside the evaluation size range.

## Evaluation notation

For each direction independently, let x be an integer point of the destination grid of the pull, u the estimated voxel displacement, r the true voxel displacement, and v the estimated opposite displacement. Thus the sampled source point is P(x) = x + u(x). Let S denote componentwise multiplication by spacing. Define E = S(u−r). All scores use float64 arithmetic on the returned float32 fields. M consists of destination points with a nonzero ground-truth label. I is the entire grid excluding its one-voxel outer boundary, and Q = M intersect I. Sixteen nonzero labels occur in each scan. Background has label zero.

## Hard orientation test

At every x in I, in each direction, the following signed determinants must all be strictly positive. The determinants use array coordinates and columns in the stated order. Let e0, e1 and e2 be the three positive unit index vectors and d(h) = P(x+h)−P(x).

* The central Jacobian J has column j equal to half the difference between d(ej) and d(−ej).
* For each of the eight independent sign triples, column j is sign[j] times d(sign[j] ej).
* The two remaining triples of columns are (d(−e0−e1), d(−e0−e2), d(−e1−e2)) and (d(e0+e1), d(e1+e2), d(e0+e2)).

These conditions require zero inverted or degenerate tested tetrahedra and zero folded volume. They also apply in the background. An invalid interface, failed numerical check, nonfinite result or failed orientation test gives zero credit.

## Directional errors

1. **Landmark** is the arithmetic mean of the Euclidean norm of E at 512 hidden grid landmarks, 32 sampled without replacement within each destination label. Units are mm.
2. **Surface** is the 95th percentile of the Euclidean norm of E on points of M whose 3×3×3 neighborhood contains another label, including background. Use reflected padding and linear quantile interpolation at index 0.95 times (count−1) on the sorted values. Units are mm.
3. **Overlap** is one minus mean Dice across labels 1 through 16. Compare the source label map pulled by u to that same map pulled by r, over the full destination grid. Each pull uses nearest center sampling, half ties toward the higher index and zero for any coordinate outside the closed grid bounds before rounding. For each label use twice the intersection count divided by the sum of counts. Every reference label has positive support.
4. **Volume** is the L2 norm on Q of the difference between the estimated and true natural log central Jacobian determinants divided by the L2 norm on Q of the true log determinant. Use the central definition above for both maps.
5. **Cycle** uses the round-trip residual C(u,v)(x) = u(x)+v(x+u(x)). Let t be the true opposite displacement. The error is the arithmetic mean of the absolute components of S(C(u,v)(x)−C(r,t)(x)) over three components and x in M. Both compositions sample trilinearly with the spatial operator border convention. The subtracted reference residual accounts for compositional error on the discrete grid. Units are mm.
6. **Bending** is the L2 norm of the pure axial second derivatives of E divided by that of the same derivatives of Sr. Combine all three vector components, all three axes and all points of Q in each norm. On axis j the derivative of a component g is (g(x+ej)−2g(x)+g(x−ej)) divided by spacing[j] squared. Both relative-error denominators are positive in every case.

## Acceptance limits

Average the two directional errors with equal weights for each case and metric. The pool is the unweighted arithmetic mean of the 12 case scores. Every entry must be at or below its limit before rounding.

| Error | Pool | Each case |
|---|---:|---:|
| Landmark (mm) | 0.405 | 0.550 |
| Surface (mm) | 0.850 | 1.015 |
| Overlap | 0.029 | 0.045 |
| Volume | 0.260 | 0.445 |
| Cycle (mm) | 0.00169 | 0.00243 |
| Bending | 0.461 | 0.635 |

Reward is 1.0 only when all checks pass, otherwise 0.0.
