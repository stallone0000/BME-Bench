# Sparse ventricular cine reconstruction

## Scanner and target

Each exam contains two phase-synchronized repeats of five short-axis cine planes. The reference is a real, nonnegative, unitless magnitude field on 17 planes and 8 frames. Image indices are zero based. Voxel centres have coordinates (1.8x, 1.8y, 4z) mm from the centre of the top-left voxel of plane 0. Columns x increase right, rows y down and z from apical toward basal. The heart is roughly centred in the field. In this orientation the rounder left blood pool generally lies to the right of the crescent-shaped right pool. Blood is bright (typically 0.45–0.7), myocardium intermediate (around 0.2) and background darker. Expect partial volume, intensity shading, papillary structures, variable wall thickness, taper, through-plane curvature and twist. The centreline may bow substantially between apex and base. Peripheral tissue can enter or leave the field of view. No target outside the sampled grid contributes to any statistic.

Frame t samples phase t/8 of a periodic heartbeat, starting near end diastole. All planes and repeats have the same clock. No frame is duplicated at the wrap. The entire exam is available offline, with no causal restriction. Anchor s corresponds exactly to z=4s, including both ends. Each acquired image is the reference plane itself before shot motion and measurement error. No slice averaging, receive-coil combination, hidden intensity rescaling or through-plane motion occurs at acquisition.

## Recovery interface

Implement `Volume.recover(self, k, shot, sigma)`. Inputs are NumPy arrays and a Python float.

* `k[r,s,t,v,u]` has shape (2,5,8,64,64), complex64. The final axes are phase-encode row and readout sample in native unshifted FFT order. Both repeats cover the entire grid.
* `shot[r,s,v]` has shape (2,5,64), int64. Each aligned block of rows 4b through 4b+3 (b=0,…,15) contains the four IDs 0 through 3 in some order, fixed over frames. Each repeat and plane has its own shot parameters.
* `sigma` is the nominal additive noise standard deviation per real or imaginary component in these Fourier units, in [0.015,0.045].

Use f(i)=i/64 for i<32 and (i−64)/64 otherwise. Before noise, a sample equals the orthonormal 2D DFT of the reference anchor times

    exp(-2πi [ f(v) dy + f(u) dx ]).

The DFT has negative exponent, image index origin (0,0), normalization 1/64 and periodic boundaries. The displacement in pixels is that of shot[r,s,v] at t. Positive displacements move anatomy down and right respectively. The same phase convention applies at Nyquist, even for fractional translations. Shot 0 is stationary throughout. Other shots have unknown independent offsets of at most 4.5 pixels per coordinate plus a smooth, single-cycle sinusoidal variation of unknown phase with amplitude at most 0.6 per coordinate. Thus each moving coordinate has the form d₀ + A sin(2πt/8 + φ), independently parametrized per shot, repeat, plane and direction. No additional phase offset or gain is applied. Real and imaginary Gaussian noise components are independent. A sparse independent subset (probability below 0.02 per complex sample) also receives much stronger zero-mean complex Gaussian interference, component standard deviation between 0.3 and 0.6. Outlier flags and motion parameters are unavailable.

Return the motion-free anchor estimates, shape (5,8,64,64) in (s,t,y,x) order, values in [0,1]. All returned objects throughout this contract must be ordinary finite CPU torch.float32 tensors, with exact shapes and inclusive ranges. Inputs are read-only.

## Conditioning interface

Implement `CineInterpolator.forward(self, xt_1, xt_2, level)`. The two CPU float32 tensors in [0,1] contain adjacent planes in order. Both have shape (8,1,N,64,64) in (t,channel,interval,y,x) order. At level 0, N=4 and interval j runs from z=4j to 4j+4. At level 1, N=8 and j runs from z=2j to 2j+2. The odd multiples of two at level 1 are actual level 0 predictions. At each level the lower and upper planes are xt_1 and xt_2 respectively. The same interpolator instance handles both levels within an exam. No outside planes are requested. There is no spatial padding in the inputs. Internal processing boundaries are your choice.

Return two tensors `(pair, xt)`. For both, batch row t*N+j denotes the exact spatial midpoint at frame t.

* `pair` has shape (8N,2,64,64) in [0,1]. Channel 0 is the conditioning view from the lower-z side and channel 1 from the higher-z side. You may transform these images. They need not equal the endpoints.
* `xt` has shape (8N,3,32,32) in [−10,10]. It is the initial state in the supplied latent basis, with the same row and column directions as the images.

The locked engine in `models.py`, `sampler.py` and `prior.py` defines the exact transformation from this pair of tensors to a generated image. Its frozen convolutional predictor was trained on synthetic patches of adjacent ventricular sections to estimate noise in a midpoint code. It has no access to other exams, labels, global position or frame number. It can introduce bias, merge structures or distort boundaries. It uses the codec's fixed 2×2 blocks beginning at even indices and zero-padded internal convolutions. The engine uses four deterministic reverse steps, decodes, clamps generated intensities to [0,1] and retains previous planes exactly. Only its output counts. `models.reconstruct(k, shot, sigma)` exposes the full pipeline locally and returns (17,8,64,64).

## Evaluation

Sixteen hidden regimes vary anatomy, motion, contractility, receiver noise and interference. Each has two independently generated exams. No patient data are involved. For each exam let P denote the dense prediction, Q the dense reference and E=P−Q. Convert to float64 before scoring. A denotes the five anchor planes and M the twelve missing planes, taken in increasing z. RMS means square root of the arithmetic mean of squared entries over all indicated planes, frames and pixels or regions, with equal weights.

Define B(I)=clip((I−0.31)/0.13,0,1) and D=B(P[M])−B(Q[M]). Each quadrant is one Cartesian product of row and column ranges 0–31 or 32–63 inclusive. Quadrant areas measure a bright-blood proxy, with no component labeling.

| Error | Per-exam statistic | Pooled cap | Each regime cap |
|---|---|---:|---:|
| Anchor | RMS(E[A]) | 0.01055 | 0.0145 |
| Missing | RMS(E[M]) | 0.0072 | 0.00825 |
| Edge | RMS of concatenated unit forward x and y differences of E[M], omitting each direction's final unmatched sample, no padding or spacing division | 0.00836 | 0.0089 |
| Cine | RMS of E at (t+1) mod 8 minus E at t, all 17 planes, no time division | 0.00982 | 0.0129 |
| Blood | RMS(D) | 0.024 | 0.0275 |
| Regional area | RMS over missing planes, frames and quadrants of 3.24 times the signed sum of D within each quadrant, in mm² | 5.12 | L |

The regional area ceiling adjusts for the number of pixels sensitive to intensity error in the bright-blood proxy. For each exam count pixels with 0.31 < Q < 0.44 separately on each missing plane and frame, over the whole 64×64 image. Let C be the mean of these counts over both exams in the regime (192 images). Use L = min(12.1, max(6.6, 0.86 √C)) mm². The pooled cap applies directly to the area errors in mm² with no adjustment. The reference alone determines L.

For each column of scores, first take the arithmetic mean of the two per-exam statistics in each regime. The pooled statistic is the arithmetic mean of the 16 regime means. Every pooled and every regime value must be at most its cap. Exact equality to a cap passes. Scores are compared without rounding or tolerance. Reward is 1.0 only if all checks pass, otherwise 0.0. Shape, dtype, finite values, ranges and exact preservation of the recovered anchors are mandatory for every exam.

## Submission and execution

Edit only the bodies of the two named methods. The verifier checks their enclosing modules after replacing those bodies with empty statements and normalizing the Python syntax. Add any helper modules as readable .py files in /workspace and import them inside your methods. Keep all frozen model, codec, sampler and weight files unchanged. Do not replace the driver or alter runtime state to affect grading.

The verifier calls recovery once per exam on a new evaluation-mode Volume and then calls both levels on a new CineInterpolator, in order. The worker runs without gradient recording and exchanges plain tensor data with the locked engine. No tensor object identity or particular stride layout is guaranteed. A fresh worker repeats two exams in reverse order. Its dense outputs must agree with the first run within 1e−6 maximum absolute difference. No output files are required. Use deterministic offline computation with the supplied libraries on CPU, at most two threads, and no data from other exams. The worker runs with ordinary read access. Do not access tests, reference code, other processes, external resources or the worker's communication streams. Use stderr for any diagnostics. The sum of peak grader RSS and the larger of the two worker peak RSS values must be at most 3072 MiB, including the engine. The evaluation process has 570 seconds for the full suite inside the 600 second verifier limit.
