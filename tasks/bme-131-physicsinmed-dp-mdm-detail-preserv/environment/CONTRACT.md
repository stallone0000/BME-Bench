# Acquisition and reconstruction contract

## Deliverable

Edit the code **below** the line `# Editable implementation below` in both
`sampling.py` and `SAKE.py`. Helpers may live in either editable region.
Keep each prefix through that line byte-identical. Keep `engine.py` and
`physics.py` byte-identical. Each of these four modules must be a regular
file of at most 1 MiB. Only those files enter the scoring process.

Use standard Python, NumPy and SciPy in the installed CPU environment.
Each scan gets a fresh interpreter, with one BLAS thread and no writable
working directory. Return values in memory. Keep stdout empty. Treat the
inputs as read-only. Do not replace fixed functions at runtime, alter the
execution environment, inspect the verifier, use external data, identify
specific test cases or supply precomputed answers. A separate executable
or saved reconstruction has no effect on the result.

## Echo train

The scanner entry point is `engine.reconstruct(train)`. A train contains
four gradient echoes of one slice. Let H,W be the even grid dimensions
(16 through 112 each), C the number of coils (4 through 12), and S the
shot count including the reference (2 through 9). The array axes below
are in storage order. Indices start at zero.

| Key | Type | Shape | Meaning |
|---|---|---|---|
| times | float64 | 4 | Relative echo times in seconds, (0, 0.75, 1.5, 2) / 220 |
| sens | complex64 | H,W,C | Coil sensitivities fixed across echoes |
| shot | int16 | 4,H,W | Absent −1, central reference 0, peripheral shot 1 through S−1 |
| y | complex64 | 4,H,W,C | Main readouts, zero at absent bins |
| nav | complex64 | 4,S,5,5,C | Additional central readouts from every shot |
| noise | float64 | 4,C | Main receiver standard deviation per real component |
| nav_noise | float64 | 4 | Navigator standard deviation per real component |

The target at time t is the complex image

```
X(t) = (W0 + F0 exp(-2πi 220 t)) exp(i φ + (2πi f - R) t)
```

All five maps live in image coordinates. W0 and F0 are nonnegative
in-phase water and single-line fat signals at the first echo, with
W0 + F0 ≤ 1 in scanner units. Tissue is piecewise smooth with compact
support, thin features, mixed voxels and partial-volume boundaries.
The effective decay rate R lies in [0,120] per second and can have sharp
transitions. The initial phase φ in radians and field offset f in Hz
are smooth. |f| ≤ 150 Hz. Phase can wrap and the opposed signal can
change sign. The signal model uses a common effective rate and field
within each voxel. The four images share the same coordinates.

## Acquisition

Row is the first spatial axis, column the second, with origin at the
upper left. Each noise-free coil spectrum K is the orthonormal 2D DFT
of X times that coil's sensitivity. The exponent is negative, only the
frequency axes are shifted, and DC is at (H//2,W//2). The sum of squared
sensitivity magnitudes is one at every pixel to floating-point precision.
There is no spatial resampling or further receiver scaling.

For frequency bin (r,c), define

```
v = (r-H//2)/H
u = (c-W//2)/W
B[r,c] = (1, -2πv, -2πu)
P[e,s] = (1-times[e]/times[3]) P[0,s] + (times[e]/times[3]) P[3,s]
M[e,s,r,c] = exp(i dot(B[r,c], P[e,s]))
```

P has components (phase offset in radians, apparent row displacement in
pixels, apparent column displacement in pixels). Each shot has its own
affine drift. Shot 0 is identically zero. The componentwise absolute
bounds are (1.5,2,2), inclusive. The modulation acts after coil encoding.
For shot s at an acquired bin the ideal measurement is M times K for
every coil, with no conjugation. The main reference is a complete 9 by 9
square centered on DC at each echo. Its bins occur only in shot 0.
Peripheral samples can be periodic, random or variable density. A main
bin has at most one shot in each echo. A navigator is a separate read
of the central 5 by 5 bins in the same order with that shot's modulation.
It does not change the main mask.

Independent centered Gaussian noise is added to each real and imaginary
component at the specified positive scales. A minority of peripheral
main samples additionally have unflagged complex additive interference.
It can be coil-specific and can extend over adjacent bins. The central
reference and navigators have no interference.

## Reconstruction interfaces

The fixed engine creates one view dictionary per echo, in order 0 to 3.
For each it constructs `SAKE.Receiver(view, basis)` then
`sampling.Prior(view)` once. The H,W,3 array `basis` is B above.
The view contains the following entries.

* `echo` is the current integer e and `train` is the full acquisition
  dictionary above. `sens` is the shared H,W,C array. For `shot`, `y`,
  `nav`, `noise` and `nav_noise` the view holds the corresponding
  entry of train indexed by e.
* `shared` is an initially empty mutable dictionary common to all eight
  instances, private to this train. It is the only mutable input.
* `frames` is the current 4,H,W complex image stack, refreshed before
  each round of estimates. `proposals` is the 4,H,W,C complex spectral
  stack refreshed before each round of receiver updates. Neither is
  present at construction. Only use frames during estimation and
  proposals during receiver updates.

Initialization applies the fixed 3 by 3 patch lift, rank-18 SVD
projection and overlap-averaged fold to each main reference, fills the
remaining bins with zeros and decodes. Patches use unit stride and no
padding, with Fortran ordering as in the supplied lift and fold. Retain
the first 18 components in NumPy SVD order, including in a tie. Decode is the sum over coils of
the inverse centered DFT times conjugate sensitivity.

There are 25 levels with step 0 through 24. Each has stages 0, 1, 2,
each with correct False then True. For each such pass the engine calls
all four estimates in echo order from a common image snapshot, then all
four receiver updates in echo order from a common proposal snapshot.

* `Prior.estimate(image,k,band,sigma,step,stage,correct)` returns an H,W
  image estimate in the original coordinates. Inputs are this echo's
  complex image, its encoded spectrum k, the real H,W spectral weights,
  the current model noise level and the schedule indices.
* `Receiver.update(gen,sigma,step,stage,correct)` returns (p,gain).
  The proposal gen is H,W,C in reference phase. The real S,3 array p
  estimates P for this echo. It must respect the same component bounds
  and exactly zero first row on every call. Affine drift describes truth,
  with estimation errors scored below. The real H,W,C gain must lie in
  [0,1] everywhere, including absent bins.

All returned arrays must be ordinary NumPy ndarrays of numeric dtype
with finite entries at every call. No replacement of the scanner
schedule or protected operators is allowed. For clarity the fixed
transition in exact arithmetic is as follows.

* With ρ = 2 sqrt(v²+u²), the stage bands are (0.04+ρ²)^0.35,
  the indicator of ρ ≥ 0.14 and the indicator of ρ ≥ 0.36.
* σ = 0.08 (0.004/0.08)^(step/24). Adjacent σ' is the next level
  or zero at step 24. The coefficient α is 1−(σ'/σ)² for the predictor
  and 0.5 for the corrector.
* For encoded estimate L, `pc_mean` gives
  `gen = k + α min(1,band) (L-k)`. A zero band retains k.
* Each acquired entry becomes `gen + gain (y conj(Mhat) - gen)`
  with Mhat evaluated using p. Unacquired entries retain gen. Decoding
  gives the next image. The supplied code defines floating-point order.

The final images Z and final p stack have shapes 4,H,W and 4,S,3.
Intermediate estimates have no separate accuracy targets.

## Binary evaluation

There are 24 independent hidden trains, six per protocol. Each has
equal weight. The verifier reads Z as complex64 and p as float64 in
row-major order, and computes errors in double precision. Truth uses
the prescribed echo model before receiver noise and rounding. There
is no phase, scale or registration fit. Let L be the encoding of Z
with the supplied maps. Norms are Euclidean over all selected entries over all
echoes and coils unless specified. RMS means the square root of the
mean squared absolute value. Denominators and selections are nonempty.

* **Detail** is `norm(D(Z)-D(X))/norm(D(X))`. D applies
  `scipy.ndimage.gaussian_laplace` to each echo magnitude separately
  with sigma 0.85 pixels, reflect boundaries and truncate 4.0.
* **Unseen** is `norm((L-K)[U])/norm(K[U])`. U selects all missing
  bins (shot −1), including every coil.
* **Decay** is RMS of `Q(Z)-Q(X)` where `abs(X[0]) >= 0.2`.
  `Q(V) = log(max(abs(V[0]),1e-6)/max(abs(V[3]),1e-6))` pointwise
  with natural logarithm. The quantity is the dimensionless signal
  loss exponent between the in-phase echoes.
* **Calibration** is `sqrt(E² + J²/2)`. E is `norm(Z-X)/norm(X)` on the
  full complex stack including air. J is RMS of
  `dot(B[r,c], p[e,s]-P[e,s])` in radians over every echo, every
  nonreference shot and the entire grid, without wrapping.
* **Inlier** is `norm((Yhat-y)[I])/norm(K[I])`. Yhat equals L times
  Mhat using the actual shot at each main acquired bin. I selects all
  acquired coil entries without injected interference, including the
  reference. Gaussian noise remains. The injection labels are private.

Each column must meet the pooled arithmetic mean limit **and** the
corresponding protocol limit on every individual train. The protocol
rows refer respectively to staggered diagonal shot assignment, periodic
line sampling, variable density with reduced late coverage, and random
sampling with clustered interference. Compare unrounded values, with
equality permitted.

| Limit | Detail | Unseen | Decay | Calibration | Inlier |
|---|---:|---:|---:|---:|---:|
| Pooled mean | 0.00840 | 0.00868 | 0.00456 | 0.00295 | 0.01105 |
| Staggered maximum | 0.00995 | 0.00940 | 0.00490 | 0.00310 | 0.01110 |
| Periodic maximum | 0.00971 | 0.00945 | 0.00545 | 0.00350 | 0.01345 |
| Late maximum | 0.00905 | 0.01260 | 0.00555 | 0.00324 | 0.01140 |
| Bursts maximum | 0.01165 | 0.01270 | 0.00645 | 0.00418 | 0.01600 |

The scanner must run the full 4 reference projections and 600 calls
each to the estimator, reverse mean and receiver per train. Outputs
must be finite after conversion. One train is repeated in a fresh
interpreter. Both final arrays must match byte for byte. A worker
runs unprivileged, with core dumps disabled and a 1 MiB file size
limit. Use no disk output. The full verification budget is 600 seconds
on two CPU cores. Keep memory below 3 GiB for both worker peak RSS
and container working set (current usage minus inactive file cache),
sampled during execution. All integrity, execution, replay and quality
checks must pass for reward 1. Otherwise the reward is 0.
These are synthetic reconstruction criteria with no clinical safety claim.
