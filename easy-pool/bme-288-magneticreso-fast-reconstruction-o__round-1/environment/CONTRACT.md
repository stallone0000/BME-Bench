# Scanner calibration contract

## Submission boundary

Implement `Calibration.estimate(self)` in `datasets.py` and `calibrate(scan)` in `grogify.py`. The latter calls the former and returns the pair `(field, bank)`. You may change internal helpers or add local modules. Keep `engine.py` and `worker.py` byte-for-byte intact. The verifier checks their hashes and executes the worker in /workspace with Python 3. It consumes only these two numerical outputs. On an independent invocation the verifier checks that calibrate calls Calibration.estimate at least once and that its final estimate is a finite floating NumPy array with the returned field shape and maximum absolute difference from the returned field ≤1e−10. The first scan is repeated after the suite in the same worker. Both outputs must agree with their first values to maximum absolute difference ≤1e−10. Print diagnostics only to stderr. No raw imaging data, clean target, or reconstructed image is an input to your code.

Each call is one independent scan. Use that scan alone, including all shots in any order. There is no cross-scan adaptation or time history. One worker process serves the suite. No network, external files, test introspection, subprocess interaction, or changes to the verifier or installed packages. Use deterministic CPU arithmetic, two threads or fewer, at most 3072 MiB for the sum of scanner and persistent worker peak resident memory (Linux VmHWM). The probe has 60 s. Each worker response has 45 s including startup on the first request. The worker must exit successfully within 10 s of EOF. The suite through worker shutdown including probe, all scans and repeat has 540 s inside the 600 s verifier timeout. The small smoke check exercises only shapes and types.

## Array conventions

All indices begin at zero. Graded scans have square side N=32, L=20 shots, C=8 receive channels, J=5 taps and E=5 navigator echoes. The smoke check has N=12, L=2 and C=2. All coordinates use components (x,y), with x increasing across columns and y down rows. The origin is pixel (N/2,N/2). The FOV has length one on each axis. Fourier units are cycles per FOV. Each shot is one complete readout, in increasing nominal kx order from −N/2 through N/2−1, at one nominal ky. Phase encodes may arrive in any order. Each shot has its own pose and field, constant across the readout. The reference pose and zero field define the target. Echo times are seconds from excitation, field shifts in Hz, positive phase for positive shift. All observations at index l refer to the same state including all navigator echoes. No slice interpolation, acquisition delay, missing time offsets or motion during an echo train is implied.

`scan` is a dictionary of finite NumPy arrays. Complex inputs are complex128. Real inputs are float64 except that trajectory data are float32.

| Key | Shape | Meaning |
|---|---|---|
| xy | N,N,2 | At row p and column q the position is ((q−N/2)/N,(p−N/2)/N). |
| reference | C,N,N | Nominal complex receive maps at the reference pose. |
| moving | L,C,N,N | Nominal receive maps at each actual pose already sampled in object coordinates. Both map sets have unit sum of squared magnitudes over channels at each pixel. |
| scout | N,N | Independent low-resolution complex reference contrast resampled to the object grid. It has blur, receiver noise, smooth gain differences and a possible common phase difference. It is in the same approximate signal units as the anatomy. |
| times | E | Strictly increasing navigator echo times between 0 and 0.05. |
| nav | L,E,N/2,N/2 | Complex navigators on rows 0,2,…,N−2 and columns 0,2,…,N−2 of the object grid. |
| pilot | L,C,N/2,N/2 | Low-flip complex coil pilot on the same object grid as nav. |
| cov | C,C | Known Hermitian positive-definite complex imaging noise correlation matrix, unit diagonal. |
| te | scalar | Imaging echo time, positive and at most 0.05. |
| targets | N,L,2 | Nearest Cartesian point for each corrected sample, before wrapping. |
| offsets | N,L,J,2 | Actual corrected source position minus this Cartesian target, before wrapping. |
| sigma | scalar | Positive RMS magnitude of additive complex imaging noise per acquired channel sample. |

## Unobserved calibration state

The field F is in [−65,65] Hz. Its smooth low-order background can have local susceptibility lobes superimposed. A bipolar navigator has signal at shot l and pixel r

`nav[e] = a exp(−d times[e]) exp(i (b + 2π times[e] F + (e mod 2) P + error[e])) + noise[e]`.

Here a≥0, b and d (4–15 per second on graded scans) are unknown and can vary across pixels and shots. P is an unknown shot-dependent affine phase in x,y with intercept magnitude ≤3.4 rad and slopes of magnitude ≤5.4 rad/FOV. It affects only odd navigator echoes and is absent from imaging. Sparse phase contamination can cover the full circle at one echo per affected pixel. Navigator noise is independent circular complex Gaussian with RMS magnitude 0.08–0.10 on graded scans. Graded echo times in milliseconds are within 0.36 of (2,6,12.5,25.2,38). No exact temporal smoothness or common phase across pixels is guaranteed.

The nominal sensitivity maps exclude a fluctuating electronic response G[l,c]. This response is spatially constant per channel and shot. Common amplitude and phase are tracked, so the sum over c of principal complex logs of G[l,c] is zero for each l. The absolute log-magnitude is ≤0.40 and absolute phase ≤0.87 rad. A separate pilot measures

`pilot[l,c,r] = u[l,r] G[l,c] moving[l,c,r] + noise[l,c,r] + impulse[l,c,r]`.

Here r denotes the corresponding even-indexed full-resolution pixel. The unknown complex magnetization u is common to all channels at each location and shot. It has tissue-dependent magnitude and arbitrary phase. Independent circular complex Gaussian pilot noise has RMS magnitude 0.025–0.033. Sporadic additional independent circular complex Gaussian impulses (RMS 0.32 when present) affect individual channel observations. Missing data are exactly zero. Each navigator site supplies all five echoes, the pair (0,3) or (1,4), or no echoes. Most observed sites supply only a pair. A missing pilot site has all channels zero. Missing data can include contiguous holes. Calibration noise is independent of imaging noise.

Hidden scans vary field excursions, drift and sudden changes in receiver response, continuous and abrupt pose changes, anatomy, echo time, trajectory, outliers, missing data and noise coupling. No regime labels or clean measurements are supplied. The noiseless interface example uses neutral settings. No diagnostic use is intended.

## Local operator

Let h(i,j) = clip(i+j−2,0,N−1). The scanner already inverse-rotated frequencies and removed the rigid translation phase from measurements. Corrected frequencies k are rounded componentwise in float32 to nearest with ties to even, giving targets g. In `offsets[i,l,j]` the source is k[h(i,j),l]. The middle tap is the acquisition at i. Clipping repeats boundary measurements. Never reflect, wrap, or move a tap to a different shot. Rounded targets can fall outside the centered grid. Coincident targets retain separate rows of the measurement operator.

For complex anatomy X on this discrete grid, the hidden measurement at frequency k in shot l and channel c is

`Y[c,i,l] = sum_r X[r] G[l,c] moving[l,c,r] exp(2πi (te F[l,r] − k·r)) / N + noise`.

Here i in the exponent denotes the imaginary unit. The simulation uses unrounded frequencies in double precision prior to geometry export. Imaging noise n is added after G. It is zero-mean circular complex Gaussian, independent across shots and acquired indices, with E[n nᴴ] = sigma² cov for the channel column vector. Each real or imaginary component has variance sigma²/2. Clean data T use the same X, reference maps, unit gains, integer g, zero field and zero noise. There is no extra density weighting, cropping, zero padding or phase alignment.

Your outputs must be finite NumPy arrays.

* `field` is floating point, shape (L,N,N), in Hz. Its absolute value must be ≤100 everywhere. Return the estimated F used in calibration.
* `bank` is complex, shape (N,L,C,J,C). Every coefficient magnitude must be ≤5. The scanner computes `Z[o,i,l] = sum_{j,c} bank[i,l,o,j,c] Y[c,h(i,j),l]` with no conjugation or normalization. This bank must be defined independently of the withheld measurements. Worker serialization converts to float64 and complex128.

Define B[i,l,o,h,c] as the sum of bank coefficients over all taps mapping to the same h, zero for absent h. For each distinct h let B_h be the C by C matrix of those coefficients with rows o and columns c. Let `v[i,l] = sum_h trace(B_h cov B_hᴴ) / C`. On **every sample**, sqrt(v) must be ≤4. This is a local noise bound after accounting for correlation between duplicate taps.

## Evaluation

The fixed image map R is `engine.reconstruct`. It uses the reference maps followed by centered orthonormal 2D Fourier encoding sampled at g. The address is ((gy+N/2) mod N,(gx+N/2) mod N). The adjoint sums duplicate contributions. For encoding A and input D the image is the result of the provided complex conjugate gradient routine for (AᴴA+0.025 I)x=AᴴD, initialized at AᴴD, with at most 16 steps, absolute residual stop below 1e−8 and stop before nonpositive curvature. No postprocessing is applied. Comparing R(Z) to R(T) holds the sampling holes, multiplicities and reconstruction bias fixed.

Use the Euclidean norm over all entries including complex components. Write e(U,V)=‖U−V‖₂/‖V‖₂. The gradient D stacks image minus its one-pixel circular shift along each axis (current minus previous, unit pixel spacing). The field mask M contains exactly the reference pixels with |X|>0.08, independent of the scout. All denominators are positive.

| Per-scan error | Definition |
|---|---|
| Field | sqrt(mean((field−F)²)) over all shots and pixels in M, Hz |
| Multicoil | e(Z,T) |
| Image | e(R(Z),R(T)) |
| Detail | e(D R(Z),D R(T)) |
| Noise gain | sqrt(mean(v)) over all samples and shots |

Each acquisition regime contains fourteen independent scans. The score for a regime is the arithmetic mean of its per-scan errors on each axis. The pooled score is the arithmetic mean of the six regime scores on that axis. These are upper limits.

| Population | Field | Multicoil | Image | Detail | Noise gain |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.586 | 0.0895 | 0.0725 | 0.103 | 0.742 |
| Respiratory | 0.59 | 0.087 | 0.071 | 0.1 | 0.78 |
| Reposition | 0.609 | 0.0865 | 0.0705 | 0.102 | 0.733 |
| Susceptibility | 0.589 | 0.085 | 0.069 | 0.102 | 0.845 |
| LateEcho | 0.55 | 0.104 | 0.084 | 0.116 | 0.8 |
| Coupling | 0.57 | 0.083 | 0.065 | 0.094 | 0.58 |
| Intermittent | 0.7 | 0.105 | 0.085 | 0.118 | 0.78 |

Compare without rounding, using inclusive upper bounds. Reward is 1.0 only if all five pooled and all thirty regime inequalities hold and every interface, execution and physical bound passes. Otherwise reward is 0.0.
