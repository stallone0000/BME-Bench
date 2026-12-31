# Registered aortic velocity grids

Recover all three components of instantaneous blood velocity at voxel centers before acquisition blur and corruption. These are manufactured research phantoms. Shear diagnostics below describe resolved velocity near a stationary wall. They are not clinical endpoints.

## Integration

Edit `utils_registered.py` in place. The grader calls the existing `Dicoms_to_vtk.process` in a fresh directory with only your regular Python source file and byte-identical `Dicoms_to_vtk.py` and `background.py`. An unchanged submission or any change to those fixed sources fails. You may change any code in the submitted module. Keep this entry point.

```python
def reconstruct(vel, mag, venc, spacing, dt, radius, sigma):
    ...  # return one NumPy ndarray
```

A single interpreter processes multiple scans. Each answer must depend only on that scan. Use deterministic CPU computation with the installed packages, at most two threads and under 3 GiB total memory. No external files, services, persistent scan state, inspection of the grader, or manipulation of the execution environment. No other entry point or precomputed output is read. The verifier limits native BLAS pools to one thread. The full verification budget is 600 s including acquisition generation and scoring.

## Coordinates and arrays

* All inputs are real float64 arrays except `dt` and `radius`, which are Python floats. `vel` has shape (2,N,N,Z,T,3) in mm/s. Axes are encoding, x, y, z, cardiac frame, Cartesian component (x,y,z). `mag` has the first five axes and is dimensionless, in [0.04,1.4]. `venc` is (2,3) in mm/s. Encoding 0 is low range and 1 high range. Each component has its own positive range. VENC spans 250–550 and 750–2400 respectively. No vector rotation, sign change, slice reordering or unit conversion remains.
* Scored grids have N=22, Z=9, T=20. Indices start at zero. `spacing` = (d,d,h) in mm with d in [1.6,2.0] and h=3.75. Coordinates are ((i−(N−1)/2)d, (j−(N−1)/2)d, kh), a right-handed frame. Positive z is downstream. Slice zero is proximal and slice Z−1 is 30 mm downstream. These are distinct physical planes. The two scans are co-registered. Frames are simultaneous across slices and encodings, at t=l·dt with dt in [0.034,0.051] seconds from a common trigger, period T·dt with no duplicated endpoint. All frames are available offline. There is no time lag, missing index, padding frame or alignment optimization in scoring.
* The straightened, branch-free circular lumen is r < R, r = sqrt(x²+y²), R = `radius` in mm, R/d in [6.5,7.5]. Its centerline and radius are exact and fixed. The continuous flow is incompressible with no slip at r=R. Expect pulsatile through-flow, eccentric jets, secondary circulation, axial changes, and local reverse flow. The actual timing and velocity profiles are unknown. Discrete divergence and integrated section flows can reflect sampling error.
* `sigma` is length three in voxels, transverse widths equal in [0.6,0.9] and axial width in [0.45,0.75]. Before encoding, the ideal field (zero outside the lumen) is blurred on the sampled grid with a separable normalized Gaussian of these standard deviations along x,y,z only, kernel radii floor(4·sigma+0.5), nearest-value extension. Both acquisitions see the same blurred velocities. This is a velocity-domain approximation to partial volume, with no blur in time.
* Before the driver's initial correction each noisy component is folded into [−V,V) with period 2V for its own VENC V. Multiple folds are possible. The driver subtracts a fitted background after folding, without rewrapping, so the arrays need not lie in that interval. Smooth time-dependent spatial bias can remain. Stationary reference tissue may contain coherent motion contamination outside the lumen. Phase noise generally grows with VENC and decreases with magnitude. Expect independent noise, transient signal loss, spatially correlated artifacts and sparse unreliable phase samples even at good magnitude. Magnitude is a signal indicator, never a validity flag. There is no exact clean acquisition. The submitted field need not interpolate corrupted samples.
* The public blank scan uses a smaller grid to exercise the interface only. Its output is unscored.

## Hard gates

Return an ordinary NumPy ndarray (N,N,Z,T,3), native float32 or float64 in mm/s with exactly the input spatial, temporal and component order. Every value must be finite. Every vector at r ≥ R must be exactly zero, and every speed must be ≤3000 mm/s. No interpolation, clipping or mask repair is applied by the grader. Exceptions, missing results or any invariant violation on any scan fail the task.

## Accuracy

Scoring uses float64. Let U be truth, V your result and E=V−U. Unless stated otherwise, take equal weights over the indicated grid samples including all slices and frames. Norms are Euclidean. RMS means square root of the arithmetic mean of scalar squares. Each scan produces six errors.

1. **Field** is mean ‖E‖ over the lumen.
2. **Transport** is RMS over (k,l) of (d²/1000) times the sum of E_z over lumen pixels at that slice and frame. Use full pixel areas and signed flow.
3. **Jet** is mean ‖E‖ where U_z is at least the 95th percentile of all lumen U_z samples of that scan. The percentile linearly interpolates the sorted values at zero-based index 0.95·(count−1). Include all ties.
4. **Shear** uses the shell R−0.9d ≤ r < R. For either field W, let n=(x,y,0)/r and τ=0.004·(W−n(n·W))/max(R−r,0.12d) in Pa. The viscosity is 0.004 Pa·s. At each shell voxel A(W) is the frame mean of ‖τ‖. Score RMS of A(V)−A(U) across shell voxels.
5. **Oscillation** uses the same shell. O(W)=0.5·(1−‖frame mean of τ‖/max(A(W),10⁻¹²)). Score RMS of O(V)−O(U) across shell voxels.
6. **Continuity** is RMS of the discrete divergence of E at r < R−d and k=1 through Z−2 inclusive, all frames. Sum centered differences of matching Cartesian components using the two immediate neighbors, dividing by twice the corresponding spacing. No face averaging or boundary extension enters this metric.

There are 12 hidden regimes of eight scans each. For each metric take the arithmetic mean of the eight scan errors within each regime, then the arithmetic mean of those twelve values for the pooled error. All six pooled errors must meet the following limits.

| Error | Unit | Pooled limit |
|---|---|---:|
| Field | mm/s | 9.04 |
| Transport | mL/s | 2.10 |
| Jet | mm/s | 20.0 |
| Shear | Pa | 0.01402 |
| Oscillation | dimensionless | 0.00918 |
| Continuity | 1/s | 0.760 |

### Worst regime

For each regime separately, divide each of its six mean errors by the corresponding pooled limit above. Write B(a,b) = sqrt((a²+b²)/2) for two such normalized errors. Every regime must meet all five limits below. The last two tests measure persistent near-wall errors in physical units using the original scan scores. The median is the arithmetic mean of the fourth and fifth smallest of eight values, counted from one.

| Regime statistic | Limit |
|---|---:|
| B(Field, Jet) | 1.28 |
| B(Transport, Continuity) | 1.22 |
| B(Shear, Oscillation) | 1.23 |
| Median Shear | 0.0178 Pa |
| Median Oscillation | 0.0125 |

Compare unrounded values. Each limit is inclusive. Reward is 1 only when all pooled limits, all local limits and all hard gates pass, otherwise 0.
