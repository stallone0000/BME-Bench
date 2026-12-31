# Scanner calibration contract

## Submission boundary

Implement `Calibration.estimate(self)` in `datasets.py` and `calibrate(scan)` in `grogify.py`. The latter calls the former and returns the pair `(field, bank)`. You may change internal helpers or add local modules. Keep `engine.py` and `worker.py` byte-for-byte intact. The verifier checks their hashes and executes the worker in /workspace with Python 3. It consumes only these two numerical outputs. On an independent invocation the verifier checks that calibrate calls Calibration.estimate at least once and that the last estimate is a finite floating NumPy array with the returned field shape and maximum absolute difference from the returned field ≤1e−10. The first scan is repeated after the suite in the same worker. Both outputs must agree with their first values to maximum absolute difference ≤1e−10. Print diagnostics only to stderr. No raw imaging data, clean target, or reconstructed image is an input to your code.

Each call is one independent scan. Use that scan alone, including all shots in any order. There is no cross-scan adaptation or time history. One worker process serves the suite. No network, external files, test introspection, subprocess interaction, or changes to the verifier or installed packages. Use deterministic CPU arithmetic, two threads or fewer, at most 3072 MiB for the sum of scanner and persistent worker peak resident memory (Linux VmHWM). The independent probe has 60 s, checks both output shapes, numeric kinds, finiteness and absolute bounds, and tests the estimate call and agreement. The local gain test and scores use the worker outputs. Each worker response has 45 s including startup on the first request, measured from dispatch to the worker acknowledgment. The worker must exit successfully within 10 s of EOF. The suite through worker shutdown including probe, all scans and repeat has 540 s inside the 600 s verifier timeout. The small smoke check exercises only shapes and types.

## Array conventions

All indices begin at zero. Graded scans have square side N=32, L=20 shots, C=8 receive channels, J=5 taps and E=5 navigator echoes. The smoke check has N=12, L=2 and C=2. All coordinates use components (x,y), with x increasing across columns and y down rows. The origin is pixel (N/2,N/2). The FOV has length one on each axis. Fourier units are cycles per FOV. Each shot is one complete readout, in increasing nominal kx order from −N/2 through N/2−1, at one nominal ky. Phase encodes may arrive in any order. The reference pose and zero field define the target. Echo times are seconds from excitation, field shifts in Hz, positive phase for positive shift. A shot has one pose. Navigator, pilot and imaging excitation share that pose. Their field and phase terms differ as specified below. Within a shot, the imaging field itself is static while its accrued phase changes across readout samples.

`scan` is a dictionary of finite NumPy arrays. Complex inputs are complex128. Real inputs are float64 except that trajectory data are float32.

| Key | Shape | Meaning |
|---|---|---|
| xy | N,N,2 | At row p and column q the position is ((q−N/2)/N,(p−N/2)/N). |
| reference | C,N,N | Nominal complex receive maps at the reference pose. |
| moving | L,C,N,N | Nominal receive maps at each actual pose already sampled in object coordinates. Both map sets have unit sum of squared magnitudes over channels at each pixel. |
| scout | N,N | Independent low-resolution complex reference contrast resampled to the object grid. It has blur, receiver noise, smooth gain differences and a possible common phase difference. It is in the same approximate signal units as the anatomy. |
| times | E | Strictly increasing navigator echo times between 0 and 0.05. |
| nav | L,E,N/2,N/2 | Complex navigators on rows 0,2,…,N−2 and columns 0,2,…,N−2 of the object grid. |
| pilot | L,C,N/2,N/2 | Packed pair of folded complex coil echoes, defined below. |
| cov | C,C | Known Hermitian positive-definite complex imaging noise correlation matrix, unit diagonal. |
| delay | L | Pilot echo separation in seconds, 0.016–0.021. |
| te | scalar | Imaging time at the central readout sample, 0.012–0.033 seconds. |
| dwell | L | Time per imaging readout step in seconds, 0.00015–0.00026. |
| beta | L | Known complex readout noise correlation at positive lag one, magnitude ≤0.75. |
| targets | N,L,2 | Nearest Cartesian point for each corrected sample, before wrapping. |
| offsets | N,L,J,2 | Actual corrected source position minus this Cartesian target, before wrapping. |
| sigma | scalar | Positive RMS magnitude of additive complex imaging noise per acquired channel sample. |

## Unobserved calibration state

The imaging field F is in [−65,65] Hz. Offsets and gradients can jump independently between shots. Smooth curvature and localized susceptibility lobes tend to persist within a scan, with possible amplitude changes. There is no exact temporal model. The navigator alone also sees a transient affine frequency shift B per shot with intercept magnitude ≤8 Hz and x and y slopes each of magnitude ≤14 Hz/FOV. A bipolar navigator has signal at shot l and pixel r

`nav[e] = a exp(−d times[e]) exp(i (b + 2π times[e] (F+B) + (e mod 2) P + error[e])) + noise[e]`.

Here a≥0, b and d (4–15 per second on graded scans) are unknown and can vary across pixels and shots. P is an unknown shot-dependent affine phase in x,y with intercept magnitude ≤3.4 rad and slopes of magnitude ≤5.4 rad/FOV. This same P acts on odd navigator echoes and on the second pilot echo. Neither P nor B acts during imaging. Sparse phase contamination can cover the full circle at one echo per affected pixel. Navigator noise is independent circular complex Gaussian with RMS magnitude 0.08–0.10 on graded scans. Graded echo times in milliseconds are within 0.36 of (2,6,12.5,25.2,38). No exact temporal smoothness or common phase across pixels is guaranteed.

The nominal sensitivity maps exclude a fluctuating electronic response G[l,c]. This response is spatially constant per channel and shot. Common amplitude and phase are tracked, so the sum over c of principal complex logs of G[l,c] is zero for each l. The absolute log-magnitude is ≤0.40 and absolute phase ≤0.87 rad. The independent pilot uses these same gains and the imaging field. It has two echoes with complementary phase encodes and a known folding convention. Let m=N/2, H=m/2. For 0≤p<H, 0≤q<m, let r₀ and r₁ denote full-grid (row,column) indices (2p,2q) and (2(p+H),2q). Suppress shot index l. At these two sites define

`A[c,r] = G[c] moving[c,r] u[r]`

`A₂[c,r] = A[c,r] exp(−d_p[r] delay + i (P[r] + 2π delay F[r]))`.

The first echo has unknown complex magnetization u, common across channels, with arbitrary phase and tissue-dependent magnitude. The second has local decay rate d_p of 6–17 per second. After phase demodulation the two noiseless packed rows are

`pilot[c,p,q] = A[c,r₀] + A[c,r₁]`

`pilot[c,p+H,q] = A₂[c,r₀] − A₂[c,r₁]`.

There is no further fold scaling or phase factor. Independent circular complex Gaussian pilot noise of RMS magnitude 0.025–0.033 and sporadic independent circular Gaussian impulses (RMS magnitude 0.32 when present) act on individual **packed** measurements. Each absent packed echo site has all channels zero. The two echo masks may differ.

Missing data are exactly zero. Each navigator site supplies all five echoes, the pair (0,3) or (1,4), or no echoes. Most observed sites supply only a pair. Missing data can include contiguous holes. Calibration noise is independent of imaging noise.

Regimes emphasize periodic pose and frequency drift (Respiratory), abrupt changes of pose (Reposition), focal field curvature (Susceptibility), longer imaging times (LateEcho), strong interchannel correlation (Coupling), or more missing and corrupted calibration samples (Intermittent). Scans also vary anatomy, channel response, trajectory, timing, noise and field excursion. No regime labels or clean measurements are supplied. The noiseless interface example uses neutral settings, including no decay and a shorter imaging time. Numerical ranges and sampling patterns describe graded scans only. No diagnostic use is intended.

## Local operator

Let h(i,j) = clip(i+j−2,0,N−1). The scanner already inverse-rotated frequencies and removed the rigid translation phase from measurements. Corrected frequencies k are rounded componentwise in float32 to nearest with ties to even, giving targets g. In `offsets[i,l,j]` the source is k[h(i,j),l]. The middle tap is the acquisition at i. Clipping repeats boundary measurements. Never reflect, wrap, or move a tap to a different shot. Rounded targets can fall outside the centered grid. Coincident targets retain separate rows of the measurement operator.

For complex anatomy X on this discrete grid, the hidden measurement at frequency k for readout sample i in shot l and channel c uses t[i,l] = te + (i−N/2) dwell[l]. Its value is

`Y[c,i,l] = sum_r X[r] G[l,c] moving[l,c,r] exp(2πi (t[i,l] F[l,r] − k·r)) / N + noise`.

In 2πi the symbol i denotes the imaginary unit. Inside square brackets it denotes the sample index. The simulation uses unrounded frequencies in double precision prior to geometry export. Imaging noise n is added after G. It is stationary zero-mean circular complex Gaussian within each readout and independent across shots. Write K_l(h,h′) = beta[l]^(h−h′) when h≥h′ (diagonal one), and K_l(h,h′) = conj(K_l(h′,h)) otherwise. For channel column vectors in one shot, E[n_h n_h′ᴴ] = sigma² K_l(h,h′) cov. Each real or imaginary component has variance sigma²/2. Clean data T use the same X, reference maps, unit gains, integer g, zero field and zero noise. There is no extra density weighting, cropping, zero padding or phase alignment.

Your outputs must be finite NumPy arrays.

* `field` is floating point, shape (L,N,N), in Hz. Its absolute value must be ≤100 everywhere. Return the estimated F used in calibration.
* `bank` is complex, shape (N,L,C,J,C). Every coefficient magnitude must be ≤5. The scanner computes `Z[o,i,l] = sum_{j,c} bank[i,l,o,j,c] Y[c,h(i,j),l]` with no conjugation or normalization. This bank must be defined independently of the withheld measurements. Worker serialization converts to float64 and complex128.

Define W[i,l,o,h,c] as the sum of bank coefficients over all taps mapping to the same h, zero for absent h. For each distinct h let W_h be the C by C matrix of those coefficients with rows o and columns c. Let `v[i,l] = sum_{h,h′} K_l(h,h′) trace(W_h cov W_h′ᴴ) / C`. On **every sample**, sqrt(v) must be ≤1.10. This bound includes the correlation between different acquired samples and the exact reuse of clipped edge samples. The real part is floored at zero before taking the square root to remove roundoff.

## Evaluation

The fixed image map R is `engine.reconstruct`. It uses the reference maps followed by centered orthonormal 2D Fourier encoding sampled at g. The address is ((gy+N/2) mod N,(gx+N/2) mod N). The adjoint sums duplicate contributions. For encoding A and input D the image is the result of the provided complex conjugate gradient routine for (AᴴA+0.025 I)x=AᴴD, initialized at AᴴD, with at most 16 steps, absolute residual stop below 1e−8 and stop before nonpositive curvature. No postprocessing is applied. Comparing R(Z) to R(T) holds the sampling holes, multiplicities and reconstruction bias fixed.

Use the Euclidean norm over all entries including complex components. Write e(U,V)=‖U−V‖₂/‖V‖₂. The gradient D stacks image minus its one-pixel circular shift along each axis (current minus previous, unit pixel spacing). The field mask M contains exactly the reference pixels with |X|>0.08, independent of the scout. All denominators are positive.

| Per-scan error | Definition |
|---|---|
| Field | sqrt(mean((field−F)²)) over all shots and pixels in M, Hz |
| Multicoil | e(Z,T) |
| Ghost | ‖(R(Z)−R(T))[outside M]‖₂ / ‖R(T)‖₂, excess exterior signal relative to the entire target image |
| Detail | e(D R(Z),D R(T)) |
| Noise gain | sqrt(mean(v)) over all samples and shots |

Each acquisition regime contains sixteen independent scans covering different scanner configurations. The score for a regime is the arithmetic mean of its per-scan errors on each axis. The pooled score is the arithmetic mean of the six regime scores on that axis. These are upper limits.

| Population | Field | Multicoil | Ghost | Detail | Noise gain |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.3412 | 0.05756 | 0.03469 | 0.08321 | 0.6121 |
| Respiratory | 0.3364 | 0.05394 | 0.03415 | 0.08264 | 0.6638 |
| Reposition | 0.3325 | 0.05364 | 0.03291 | 0.07995 | 0.6556 |
| Susceptibility | 0.3702 | 0.0605 | 0.03595 | 0.09206 | 0.7283 |
| LateEcho | 0.3129 | 0.07098 | 0.04138 | 0.0931 | 0.664 |
| Coupling | 0.3391 | 0.04736 | 0.02825 | 0.06765 | 0.3943 |
| Intermittent | 0.3994 | 0.06625 | 0.0399 | 0.09444 | 0.6441 |

Compare without rounding, using inclusive upper bounds. Reward is 1.0 only if all five pooled and all thirty regime inequalities hold and every interface, execution and physical bound passes. Otherwise reward is 0.0.
