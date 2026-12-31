# Sequence encoder contract

## Entry point

Work in `/workspace`. Modify `motion.py`, keeping `class Tracker(Motion)` with the inherited constructor, image pairing and renderer. You may add importable helper modules. Keep `layers.py`, `field.py`, `gradients.py` and `chords.py` byte-identical. No additional installation, GPU or network. Python 3 runs in isolated mode with the workspace on the import path. A fresh instance is created per scan in a persistent process. Work deterministically and independently per scan. Use only the supplied arrays, code and installed libraries. No external predictions, test inspection, process manipulation or cross-scan learning. Leave stdout for the harness. Send any diagnostics to stderr.

The harness calls `tracker._encode(source_images, target_images, case)`. Return a finite native float64 NumPy array of shape (6,150). Row i is the code for target frame i+1 relative to frame 0. Read inputs without modification. The grader sends only codes to a separate renderer. All code paths must complete within the 600 s verification window for the full suite on two CPUs. Keep total memory below 3 GiB including the grader. The grader limits numerical thread pools to one per process for these small arrays.

## Scanner and observations

Each study is a simulated left ventricular short-axis slice. All arrays except the images are float64. `case` has the following keys.

* `times` (7,) in seconds. Time zero is end-diastole (ED). The remaining six acquisition times increase strictly through contraction and relaxation, all within one second. They need not be uniform. All frames are available together. There is no periodic extension or assumed return to ED. No inter-frame interpolation is scored.
* `radii` (2,) gives the ED endocardial and epicardial radii in mm. The ED wall is a circular annulus centered on (0,0), with inner radius 18–24 mm and outer radius 29–35 mm. The tissue undergoes smooth nonrigid, approximately area-preserving in-plane motion. Apparent area can change with through-plane motion. Regional deformation and global motion can peak at different times.
* `images` (7,96,96,2) complex128. Pixel [row,col] has center (x,y) = (col−47.5,row−47.5) mm. Positive x points right, positive y down. Pixel spacing is 1 mm on both axes. Outside the sampled square there is no measurement. Treat any requested extension as zero with no valid support. There is no spatial wraparound. No particular interpolation between pixel centers is required. Argument `source_images` contains six copies of the ED image and `target_images` is images[1:], each (6,96,96,2).
* `pitch` is a Python float in mm, common to both tags (6–10 mm). Channels 0 and 1 are complex positive-frequency tag harmonics along x and y. At ED the nominal phase increases by 2π per pitch along that axis, with unknown phase offsets and smooth spatial deviations. In an ideal acquisition, the phase at the moved location of each material point equals that point's ED phase modulo 2π. Complex amplitudes have arbitrary units with typical ED wall magnitude around one. Fading, local signal loss, noise, phase drift and interfering signal violate ideal transport. Outside the wall signal need not track tissue. Displacements can exceed a tag period.
* `points` (168,2) contains exact ED material coordinates (x,y) in mm. Index 7s+j is spoke s=0…23, depth j=0…6 at radius inner + j(outer−inner)/6. Spokes increment by 2π/24 clockwise from the supplied first spoke. Only the spoke index wraps.
* `anchors` (6,168,2) gives observed absolute (x,y) positions in mm for the same point indices at the six targets. Exactly 48 pairs per target are finite. Missing pairs are (NaN,NaN). Observer errors include gross mismatches. Neither the observations nor the image intensities are ground truth.

## Decoder and physical checks

The fixed network in `field.py` defines the meaning of the output. It consumes ED coordinates, never incremental displaced positions. In exact arithmetic the first 75 code entries weight the x displacement and the last 75 the y displacement, both in mm. For each triple (m,w,b) in `field.MODES` in list order, its activation is sin(m θ + w q + b), with θ = atan2(y,x) in radians and q = (2r−inner−outer)/(outer−inner), r = hypot(x,y). Both signs of coefficients are supported. Time selects the row and has no additional effect. ED displacement is exactly zero. The supplied double precision PyTorch forward pass is authoritative. `Motion.render(points,codes,radii,times)` returns target displacements u, strain E and deformation gradient F. All derivatives are in physical Cartesian coordinates at fixed time.

All checks apply at every target. P = X+u(X) must lie in [−47.5,47.5]² at all 168 landmarks. At those points and all strain probes require 0.65 ≤ det(F) ≤ 1.40, F = I + ∂u/∂X. For every adjacent-spoke and adjacent-depth cell let a,b be the inner and outer vertices on the first spoke and c,d the corresponding vertices on the next. On predicted coordinates require cross(b−a,c−a) and cross(c−d,b−d) both strictly positive, where cross(v,w) = vx wy − vy wx. A single violation fails. These are sampled checks, with no extrapolation beyond the annulus.

## Errors and aggregation

Truth comes from the noiseless forward deformation. For each scan compute the following five root mean square errors. A vector contributes its squared Euclidean norm, with no division by component count. Each target has equal weight.

1. **Position** in mm over 168 predicted landmark locations per target.
2. **Global strain** in percentage points over two equally weighted scalars per target. Each chord strain is 100 times (target length / ED length − 1). Average 24 inner-to-outer chords for radial strain. Average all 168 adjacent-spoke chords at equal depth, including the closing edge, for circumferential strain. Subtract corresponding truth averages before squaring.
3. **Local radial strain** in percentage points. Probes form 48 equally spaced spokes with an independent angular offset in [0,2π/48) and nine equally spaced radii including both boundaries. The same probes apply to every time in a scan. With E = (FᵀF−I)/2, compare 100 nᵀE n to truth at each probe, where n is the outward unit vector from the ED probe centroid. Truth F uses central differences of the noiseless position map at ±0.0001 mm on each Cartesian axis, extending the smooth map across the wall boundaries.
4. **Local circumferential strain** as above, replacing n by (−ny,nx).
5. **Interval velocity** in mm/s over landmarks and six successive intervals including ED to frame 1. Compare (P[i+1]−P[i])/(times[i+1]−times[i]) to the corresponding true velocity. The ED positions are shared exactly.

For each metric, take the square root only after averaging squared errors across all samples in the group. A group is either the entire suite or one regime. All scans have equal counts. Pass requires every pooled value and every individual regime value at or below its respective cap. Use unrounded double precision, inclusive ties and no ranking. The binary reward is one only if the interface, integrity, physical and error checks all pass.

The suite contains 12 regimes with eight studies each. The caps are

| Error | Pooled | Each regime |
|---|---:|---:|
| Position (mm) | 0.162 | 0.199 |
| Global strain (pp) | 0.469 | 0.640 |
| Local radial (pp) | 2.05 | 2.46 |
| Local circumferential (pp) | 1.015 | 1.24 |
| Interval velocity (mm/s) | 1.20 | 1.47 |

`smoke.py` checks the interface only. It does not score accuracy or physical validity.
