# Acquisition and reconstruction contract

## Deliverable

Edit `leapCT.py` and `detector.py` in place. Keep the class entry point `leapCT.CTReconstructor(data)`. Both modules must be ordinary Python files. The verifier copies them into a clean directory alongside the supplied geometry, worker adapter and read-only copies of sampler.py, models.py, path.py and prior.npy. These modules are importable by name. The prior weights are resolved relative to sampler.py. The editable modules can import each other, the standard library and installed numerical packages including NumPy and SciPy. The controller runs its own isolated copy of the fixed prior. No other submission files, working directory state or environment customizations are loaded. Leave the driver, geometry, model, path and weights unchanged. The verifier checks their digests.

The engine runs in a dedicated unprivileged CPU process, with single-threaded math libraries, across 12 independent examinations of two epochs each. Use only the supplied inputs, modules, weights and within-examination state. Keep stdout free for the adapter. Do not access test files or other processes, modify the harness, start services, retrieve external data or specialize to known test identities. Use deterministic arithmetic and seed any randomness. The entire verification has 600 s, two CPU cores and a 3 GiB combined working memory budget. The grading process has a 585 s inner wall clock cutoff including startup and verification. A monitor samples the sum of process resident sizes in the container about every 100 ms, counting shared pages in each process. Exceeding 3 GiB on any sample fails. There is no speed score.

## Causal protocol

Each examination covers a baseline (epoch 0) and a sparser contrast scan (epoch 1) of the same two registered sections. Detector persistence carries across the boundary. Channel bias is constant within an examination. Tissue can enhance or wash out locally, including changes on a single section. Geometry, drift, pulse spectrum and fluence may change.

A new instance is constructed for each epoch. All views within the current epoch are available together. No data from the next epoch are sent until all current stages and probes have finished. The last prior output and final calibration are irrevocable. The controller replays the baseline exposures with this committed estimate to initialize the next detector state. Subsequent estimates cannot revise earlier scores. Both instances run in the same interpreter. They may share past observations and derived estimates within an examination. Reset all examination state on epoch 0.

## Physical coordinates

Each epoch has two adjacent axial slices. Images are indexed `[slice,row,column]`. The positive x axis points along increasing columns and positive y along increasing rows. Pixel centers are at `(column − (N−1)/2, row − (N−1)/2)` in pixel units. One pixel is the length unit within a scan. Images express linear attenuation relative to water, with zero air and unit water. Ideal line integrals have units of water pixels. Readout is in equivalent water pixels at nominal log attenuation 0.026 per pixel. Channel bias has these units at unit incident fluence.

The constructor receives a dictionary. Arrays use C index order and float64 unless specified. Scalar fields can be zero-dimensional arrays. Treat inputs as read-only. Let `S=(2,V,B)` for V views per slice and B bins per view. The hidden domain uses N divisible by eight from 48 through 72, V from 18 through 40 and odd B from 61 through 109.

| Key | Shape | Meaning |
|---|---|---|
| n | scalar integer | N |
| mask | N,N Boolean | Pixel-center radius at most 0.48 N |
| angle | 2,V | Source polar angles in radians measured from +x toward +y. Angles can wrap beyond a full revolution. Both sections cover the circle, potentially unevenly. |
| radius | scalar | Source radius, 1.5 to 4 times N |
| pitch | scalar | Bin pitch on the isocenter plane in pixels, 0.7 to 1.1 |
| rays | tuple of two CSR matrices | Shape (V B, N²) each, one per slice |
| spread | scalar | In-plane image response coefficient h between 0.08 and 0.21 |
| y | S | Recorded projections, stored as zero where invalid |
| valid | S Boolean | Available samples |
| sigma | S | Positive observation-based estimate of the ordinary measurement noise standard deviation, unreliable for spikes, undefined physically for missing samples |
| encoder | 2,V | Noisy drift readback, clipped to [−0.4,0.4] bins |
| epoch | scalar integer | 0 or 1 |
| fluence | 2,V | Incident relative fluence I in [0.65,1.35] |
| soft | 2,V | Low-energy fraction a in [0.1,0.9] |
| retention | 2 | Decay factors r in [0,0.97] |
| fraction | 2 | Nonnegative memory weights w with sum at most 0.30 |
| memory | 2,B | Initial estimated reservoir levels for this epoch |
| reference | 2,N,N | Committed baseline prior output, zeros at epoch 0 |
| flat | B | Committed baseline offset estimate, zeros at epoch 0 |

N, B, mask, spread, retention and fraction are common to both epochs. The supplied matrices define the exact ideal projections. Each row `view*B+j` contains intersection lengths with unit squares, in flattened image order. For angle θ the source lies at radius times (cos θ, sin θ). Ray j goes through the point `(j−(B−1)/2)*pitch` along (−sin θ, cos θ) from the origin. All pixel columns are retained. The supplied CSR coefficients are authoritative, including for corner and grazing intersections. The matrix has no detector response, image smoothing, angular weighting or invalid-ray mask.

The target X is the sampled attenuation after the scanner's in-plane response. The latent material sections have approximately homogeneous tissues with fine fluctuations, abrupt transitions, thin boundaries and localized changes in shape and contrast across slices. The image response is separable, with weights `[h,1−2h,h]` on each axis, reflected edge samples including the edge itself, then zero outside the mask. X already includes that response. Do not report the latent material sections.

For image U let P be its ideal projection by the supplied matrices. For drift D in bins the linear detector response at a view is

    L_D(U)[j] = (0.22 − D/2) P[j−1] + 0.56 P[j] + (0.22 + D/2) P[j+1].

Use zero extension at both ends, independently per view. D varies by slice and view. The linear response ends here. A single panel receives pulses in order (slice 0, view 0), (slice 1, view 0), (slice 0, view 1), (slice 1, view 1) and so on. Use array order even where angles wrap. For one pulse let l be its B-vector from L_D(X), I and a its scalars from the table, and M the incoming two-by-B reservoir state. Exponentials, division and natural logarithms act elementwise. The two spectral components have attenuation coefficients 0.036 and 0.018 per water pixel. The complete noiseless readout H is defined by the following equations applied in that order.

    p = I * (a * exp(−0.036 l) + (1−a) * exp(−0.018 l))
    F = (1−w[0]−w[1]) * p + w[0] * M[0] + w[1] * M[1]
    H = −log(F/I) / 0.026 + C/I
    M_next[k] = r[k] * M[k] + (1−r[k]) * p    for k = 0,1

C is a signed B-vector shared by both sections, all views and both epochs, bounded by ±1.5. Reservoirs start at ones in epoch 0. Every pulse updates both reservoirs, even if completely unobserved. The next epoch starts with the preceding terminal state, with no extra decay. True measurements use the true history. The input `memory` uses the submitted history. Noise, bias and impulse errors never feed back into M. These convex mixtures preserve a constant photon level when both reservoirs equal that level.

### Corruption and coverage

Independent zero-mean Gaussian noise has standard deviation `s(q)=0.0038+0.0016*clip(q/N,0,1)` at q=H. Occasional signed impulses of magnitude 0.25 through 1.8 are then added. Invalid readouts are replaced by zero. The reported `sigma` equals s(y). Impulse locations are unknown. Ordinary samples are valid with no impulse. Every unlocked slice-view has at least 85% of B ordinary, and each channel on each slice has at least 65% of V ordinary per epoch. A slice-view is locked exactly when all its samples are invalid. Its true drift equals its encoder reading. Other readings have additive normal error with standard deviation 0.095 bin before clipping. True drift lies in [−0.4,0.4].

At truth, for each unlocked slice-view and its ordinary bins J, define the same-pulse derivative at fixed incoming memory, image and bias. Let u[j]=(P[j+1]−P[j−1])/2 with P the ideal projection of X and l=L_D(X). The following conditioning lower bound holds per unlocked slice-view.

    v = (1−sum(w)) I (0.036 a exp(−0.036 l) + 0.018 (1−a) exp(−0.018 l)) u / (0.026 F)
    sqrt(sum over j in J of (v[j] / s(H[j]))²) ≥ 700 inverse bins

## Interface and invariants

One instance handles one epoch. It receives four successive calls to `apply_data_consistency(x, stage)` for integer stages 0 through 3. At stage zero x is a zero (2,N,N) image. At subsequent stages x is the fixed prior's output from the preceding stage. Instance state can persist within an epoch. Each call returns five real numeric items in this order.

| Item | Required value at every stage |
|---|---|
| z | (2,N,N) candidate image, [0,2.5], exactly zero off mask |
| d | (2,V) drift in [−0.4,0.4], exactly encoder on locked views |
| b | (B,) offsets in [−1.5,1.5] |
| token | scalar 0 for sharper or 1 for softer tissue statistics |
| guidance | scalar [0,1.5], with 0 selecting the shared prior and 1 the selected domain |

All array entries and scalars must be finite and real. Use integer or floating NumPy dtypes, with shape () for each scalar. The adapter converts them to float64. After every call the same instance must support both probes at that returned d.

* `A(f)` returns `L_d(f)` of shape S, before spectral conversion, memory and bias.
* `AT(g)` returns its Euclidean transpose applied to g, shape (2,N,N).

Probe order is A then AT. One independent standard normal array of each input shape is used per stage. Both probes cover the entire rectangle and all bins, including invalid samples, with no support clipping. Maximum absolute error against the corresponding operator must be at most 1e−7 for each probe.

The frozen `sampler.Sampler.advance(z, mask, stage, token, guidance)` processes every candidate including stage 3. It returns a bounded, masked image using the shipped tissue prior. The model was trained offline on separate synthetic patch populations. Its output can alter genuine details or introduce unsupported structure. The scored image Z is the **last prior output**. The scored d and b are those returned at stage 3. Local sampler calls are optional and count toward the same resource limits. They have no effect on the controller’s independent calls. Each call uses the fixed stage time, 8×8 patches at stride four, four pixels of zero padding on all sides, and a uniform mean over the four predictions at each pixel. The shipped implementation defines the exact arithmetic. The starter is incomplete and its numerical operators are unverified.

## Binary score

The 12 distinct examination conditions are grouped into four acquisition regimes of three examinations each. Every examination is scored on all five errors. For each error the pooled statistic is the unweighted arithmetic mean of the 12 examination values. Each regime also has a separate upper bound on its **maximum** examination value, common to all four regimes. Thus no examination can exceed the maximum ceiling. Lower values are better. All comparisons include equality. Scores use unrounded values. Tied maxima have the same effect regardless of examination order.

For an examination write e = Z−X with indices [epoch,slice,row,column]. Let R be the square root of the arithmetic mean of squared entries. All image metrics use only in-mask pixels. Differences are signed before squaring. Use all entries across the indicated dimensions in a single R per metric, concatenating flattened arrays when epoch lengths differ. There is no alignment, rescaling or windowing.

| Error | Examination value | Pooled ceiling | Regime maximum ceiling |
|---|---|---:|---:|
| Attenuation | R(e) over both epochs and sections | 0.000930 | 0.001020 |
| Temporal | R(e[1]−e[0]) over both sections | 0.000225 | 0.000259 |
| Section | R(e[:,1]−e[:,0]) over both epochs | 0.000423 | 0.000510 |
| Calibration | Combined standard ramp and flat-field stability error | 0.001350 | 0.001650 |
| Projection | R(H_est−H_true) across both complete noiseless grids including missing and impulse positions | 0.007150 | 0.008250 |

The calibration test expresses both detector errors in water pixels. On a standard input ramp with slope +2 or −2 water pixels per bin, the linear response error due to drift is +2(d−D) or −2(d−D) respectively. The test adds the offset error at unit fluence, without the spectral or persistence stages. Take all combinations of the two signs, every drift entry in both epochs (including locks) and every channel error in both epochs with equal weight. The mean squared ramp error is added to the mean squared change of the channel estimates between epochs, since C is constant. Take the square root of that sum. The exact value is

    sqrt(4 R(d−D)² + R(b−C)² + R(b[1]−b[0])²).

Here the first R concatenates both epochs' drift entries. The second R concatenates both epochs' channel errors. For the last R, b[1] and b[0] denote the entire B-vectors committed at epochs 1 and 0. These are ideal local slopes at every bin, with no boundary truncation in this scalar calibration test. The opposite signs cancel the cross term and both errors contribute nonnegative power.

H_est uses Z, d and b committed separately at each epoch. H_true uses X, D and C. Both start with unit reservoirs and evolve independently across the entire examination by the stated equations. No intermediate stage affects reservoir history except through the final committed estimates.

Reward is 1 only if every stage, physical invariant, operator check, resource limit and error ceiling passes and the worker exits cleanly. Any failure, invalid output, crash or timeout gives 0. The public smoke fixture checks stage-zero shapes and finiteness only on a reduced example outside the graded domain.
