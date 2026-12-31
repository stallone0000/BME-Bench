# Scanner calibration contract

## Submission boundary

Implement `Calibration.estimate(self)` in `datasets.py` and `calibrate(scan)` in `grogify.py`. The latter calls the former and returns the pair `(field, bank)`. You may change internal helpers or add local modules. Keep `engine.py` and `worker.py` byte-for-byte intact. The verifier checks their hashes and executes the worker in /workspace with Python 3. It consumes only these two numerical outputs. Print diagnostics only to stderr. No raw data, clean target, or image is an input to your code.

Each call is one independent scan. Use that scan alone, including all shots in any order. There is no cross-scan adaptation or time history. One worker process serves the suite. No network, external files, test introspection, subprocess interaction, or changes to the verifier or installed packages. Use deterministic CPU arithmetic, two threads or fewer, at most 3 GiB total memory including the scanner. Verification has a 600 s limit. The small smoke check exercises only shapes and types.

## Array conventions

All indices begin at zero. Graded scans have square side N=32, L=20 shots, C=8 prewhitened receive channels, J=5 taps and E=5 navigator echoes. The smoke check has N=12, L=2 and C=2. All coordinates use components (x,y), with x increasing across columns and y down rows. The origin is pixel (N/2,N/2). The FOV has length one on each axis. Fourier units are cycles per FOV. Each shot is one complete readout, in increasing nominal kx order from −N/2 through N/2−1, at one nominal ky. Phase encodes may arrive in any order. Each shot has its own pose and field, constant across the readout. The reference pose and zero field define the target. Echo times are seconds from excitation, field shifts in Hz, positive phase for positive shift. All observations at index l refer to the same state including all navigator echoes. No slice interpolation, acquisition delay, missing time offsets or motion during an echo train is implied.

`scan` is a dictionary of finite NumPy arrays. Complex inputs are complex128. Real inputs are float64 except that trajectory data are float32.

| Key | Shape | Meaning |
|---|---|---|
| xy | N,N,2 | At row p and column q the position is ((q−N/2)/N,(p−N/2)/N). |
| reference | C,N,N | Complex receive maps at the reference pose. |
| moving | L,C,N,N | Receive maps at each actual pose already sampled in object coordinates. Both map sets have unit sum of squared magnitudes over channels at each pixel. |
| scout | N,N | Independent low-resolution complex reference contrast resampled to the object grid. It has blur, receiver noise, smooth gain differences and a possible common phase difference. It is in the same approximate signal units as the anatomy. |
| times | E | Strictly increasing navigator echo times between 0 and 0.05. |
| nav | L,E,N/2,N/2 | Complex navigators on rows 0,2,…,N−2 and columns 0,2,…,N−2 of the object grid. |
| te | scalar | Imaging echo time, positive and at most 0.05. |
| targets | N,L,2 | Nearest Cartesian point for each corrected sample, before wrapping. |
| offsets | N,L,J,2 | Actual corrected source position minus this Cartesian target, before wrapping. |
| sigma | scalar | Positive RMS magnitude of additive complex white noise per acquired channel sample. |

The latent continuous-valued field F varies smoothly in space with low-order background and possible local susceptibility deviations. At the observed pixels, navigator signal has the form

`a exp(i (b + 2π times[e] F + error[e])) + noise[e]`.

Unknown nonnegative amplitude a and unknown phase b can vary across pixels and shots but are common across echoes at a given location and shot. Sparse echo-specific phase errors can cover the full circle. Complex noise is independent, circular and Gaussian. A completely missing pixel has all echoes exactly zero. Fields lie within ±65 Hz. No temporal smoothness guarantee applies across shots. The test set varies trajectory, receive profile, breathing-like drift, abrupt and continuous motion, anatomy, echo time, spatial variation, dropout, phase contamination and SNR. No diagnostic use is intended.

## Local operator

Let h(i,j) = clip(i+j−2,0,N−1). The scanner already inverse-rotated frequencies and removed the rigid translation phase from measurements. Corrected frequencies k are rounded componentwise in float32 to nearest with ties to even, giving targets g. In `offsets[i,l,j]` the source is k[h(i,j),l]. The middle tap is the acquisition at i. Clipping repeats boundary measurements. Never reflect, wrap, or move a tap to a different shot. Rounded targets can fall outside the centered grid. Coincident targets retain separate rows of the measurement operator.

For complex anatomy X on this discrete grid, the hidden measurement at frequency k in shot l and channel c is

`Y[c,i,l] = sum_r X[r] moving[l,c,r] exp(2πi (te F[l,r] − k·r)) / N + noise`.

Here i in the exponent denotes the imaginary unit. The simulation uses unrounded frequencies in double precision prior to geometry export. Noise is independent across channels, shots and acquired samples, with real and imaginary variance sigma²/2. Clean data T use the same X, reference maps, integer g, zero field and zero noise. There is no extra density weighting, cropping, zero padding or phase alignment.

Your outputs must be finite NumPy arrays.

* `field` is floating point, shape (L,N,N), in Hz. Its absolute value must be ≤100 everywhere. Return the estimated F used in calibration.
* `bank` is complex, shape (N,L,C,J,C). Every coefficient magnitude must be ≤5. The scanner computes `Z[o,i,l] = sum_{j,c} bank[i,l,o,j,c] Y[c,h(i,j),l]` with no conjugation or normalization. This bank must be defined independently of the withheld measurements. Worker serialization converts to float64 and complex128.

Define B[i,l,o,h,c] as the sum of bank coefficients over all taps mapping to the same h, zero for absent h. Let `v[i,l] = sum_{o,h,c} |B[i,l,o,h,c]|² / C`. On **every sample**, sqrt(v) must be ≤4. This is a local noise bound after accounting for correlation between duplicate taps.

## Evaluation

The fixed image map R is `engine.reconstruct`. It uses the reference maps followed by centered orthonormal 2D Fourier encoding sampled at g. The address is ((gy+N/2) mod N,(gx+N/2) mod N). The adjoint sums duplicate contributions. For encoding A and input D the image is the result of the provided complex conjugate gradient routine for (AᴴA+0.025 I)x=AᴴD, initialized at AᴴD, with at most 16 steps, absolute residual stop below 1e−8 and stop before nonpositive curvature. No postprocessing is applied. Comparing R(Z) to R(T) holds the sampling holes, multiplicities and reconstruction bias fixed.

Use the Euclidean norm over all entries including complex components. Write e(U,V)=‖U−V‖₂/‖V‖₂. The gradient D stacks image minus its one-pixel circular shift along each axis (current minus previous, unit pixel spacing). The field mask M contains exactly the reference pixels with |X|>0.08, independent of the scout. All denominators are positive.

| Per-scan error | Definition | Pooled ceiling | Every regime ceiling |
|---|---|---:|---:|
| Field | sqrt(mean((field−F)²)) over all shots and pixels in M, Hz | 0.503 | 0.630 |
| Multicoil | e(Z,T) | 0.108 | 0.131 |
| Image | e(R(Z),R(T)) | 0.096 | 0.128 |
| Detail | e(D R(Z),D R(T)) | 0.237 | 0.328 |
| Noise gain | sqrt(mean(v)) over all samples and shots | 1.130 | 1.530 |

There are 12 regimes, ten with three scans each and two with six scans each. Within each regime take the arithmetic mean of the per-scan scores separately for each axis. The pooled score is the unweighted arithmetic mean of the twelve regime scores on that axis. Compare without rounding, using inclusive upper bounds. Reward is 1.0 only if all five pooled and all sixty regime inequalities hold and every interface, execution and physical bound passes. Otherwise reward is 0.0.
