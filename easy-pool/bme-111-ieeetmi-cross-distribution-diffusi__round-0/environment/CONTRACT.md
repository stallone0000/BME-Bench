# Acquisition and reconstruction contract

## Deliverable

Edit `leapCT.py` and `detector.py` in place. Keep the class entry point `leapCT.CTReconstructor(data)`. Both modules must be ordinary Python files. The verifier copies them into a clean directory alongside the supplied geometry and worker adapter. They can use each other, the standard library and installed numerical packages including NumPy and SciPy. The fixed prior runs separately. No other submission files, working directory state or environment customizations are loaded. Leave the driver, geometry, model, path and weights unchanged. The verifier checks their digests.

The engine runs in a dedicated unprivileged CPU process, with single-threaded math libraries, across 12 acquisitions. It must operate on its arguments alone. Keep stdout free for the adapter. Do not access test files or other processes, modify the harness, start services, retrieve external data or specialize to known test identities. Use deterministic arithmetic and seed any randomness. The entire verification has 600 s, two CPU cores and a 3 GiB combined working memory budget. There is no speed score.

## Physical coordinates

Each acquisition has two adjacent axial slices. Images are indexed `[slice,row,column]`. The positive x axis points along increasing columns and positive y along increasing rows. Pixel centers are at `(column − (N−1)/2, row − (N−1)/2)` in pixel units. One pixel is the length unit within a scan. Images express linear attenuation relative to water, with zero air and unit water. Projections are log attenuation divided by the log attenuation of one water pixel. Calibration offsets use the same unit.

The constructor receives a dictionary. Arrays use C index order and float64 unless specified. Scalar fields can be zero-dimensional arrays. Treat inputs as read-only. Let `S=(2,V,B)` for V views per slice and B bins per view. The hidden domain uses N divisible by eight from 48 through 72, V from 24 through 40 and odd B from 61 through 109.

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

The supplied matrices define the exact ideal projections. Each row `view*B+j` contains intersection lengths with unit squares, in flattened image order. For angle θ the source lies at radius times (cos θ, sin θ). Ray j goes through the point `(j−(B−1)/2)*pitch` along (−sin θ, cos θ) from the origin. All pixel columns are retained. The matrix has no detector response, image smoothing, angular weighting or invalid-ray mask.

The target X is the sampled attenuation after the scanner's in-plane response. The latent material sections have approximately homogeneous tissues with fine fluctuations, abrupt transitions, thin boundaries and localized changes in shape and contrast across slices. The image response is separable, with weights `[h,1−2h,h]` on each axis, reflected edge samples including the edge itself, then zero outside the mask. X already includes that response. Do not report the latent material sections.

For image U let P be its ideal projection by the supplied matrices. For drift D in bins the linear detector response at a view is

    L_D(U)[j] = (0.22 − D/2) P[j−1] + 0.56 P[j] + (0.22 + D/2) P[j+1].

Use zero extension at both ends, independently per view. D varies by slice and view. Channel offset C is shared by all views and both slices. The clean measurement is `H(X,D,C) = L_D(X) + C`, broadcasting over the first two indices. Noise is heteroscedastic, approximately Gaussian with occasional large signed impulses. Missing samples can be isolated or clustered. Channel offsets are signed and may contain large individual excursions. The encoder has ordinary error of order one tenth of a bin. Scores use all views, including missing data.

### Calibration coverage guaranteed for every graded scan

An ordinary sample is valid and has no added impulse. Its independent Gaussian noise has true standard deviation s in [0.0035, 0.009] projection units. The supplied `sigma` estimates this scale. Neither s nor impulse flags are separate inputs. The following bounds describe the acquisition at ground truth, with counts taken after removing invalid samples and impulses.

* A slice-view is locked exactly when all its bins are invalid. Its true D equals its encoder reading. Every other slice-view is unlocked and has at least 85% of its B bins ordinary.
* For every unlocked slice-view, let J be its ordinary bins and P the ideal projection of X with the same zero extension as above. The drift sensitivity `sqrt(sum over j in J of ((P[j+1] − P[j−1]) / (2 s[j]))²)` is at least 2000 inverse bins. This bounds the change in the mean response per bin of drift in noise units, with X and C fixed.
* For every channel j on **each slice separately**, at least 80% of all V views have an ordinary sample at j. Locked views count in the denominator. All B offsets are scored.

## Interface and invariants

One instance handles one pair. It receives four successive calls to `apply_data_consistency(x, stage)` for integer stages 0 through 3. At stage zero x is a zero (2,N,N) image. At subsequent stages x is the fixed prior's output from the preceding stage. Instance state can persist within a pair. Each call returns five real numeric items in this order.

| Item | Required value at every stage |
|---|---|
| z | (2,N,N) candidate image, [0,2.5], exactly zero off mask |
| d | (2,V) drift in [−0.4,0.4], exactly encoder on locked views |
| b | (B,) offsets in [−1.5,1.5] |
| token | scalar 0 for sharper or 1 for softer tissue statistics |
| guidance | scalar [0,1.5], with 0 selecting the shared prior and 1 the selected domain |

All array entries and scalars must be finite and real. The adapter converts them to float64. After every call the same instance must support both probes at that returned d.

* `A(f)` returns `L_d(f)` of shape S, with no offset.
* `AT(g)` returns its Euclidean transpose applied to g, shape (2,N,N).

One independent standard normal array of each input shape is used per stage. Both probes cover the entire rectangle and all bins, including invalid samples, with no support clipping. Maximum absolute error against the corresponding operator must be at most 1e−7 for each probe.

The frozen `sampler.Sampler.advance(z, mask, stage, token, guidance)` processes every candidate including stage 3. It returns a bounded, masked image using the shipped tissue prior. The model was trained offline on separate synthetic patch populations. Its output can alter genuine details or introduce unsupported structure. The scored image Z is the **last prior output**. The scored d and b are those returned at stage 3. The verifier owns the sampler. You can call it locally for experiments from the workspace. The starter is incomplete and its numerical operators are unverified.

## Binary score

For each acquisition let `e=Z−X` and `R(a)=sqrt(mean(a²))` over the specified entries. Let M contain the in-mask pixels. Differences are signed before squaring. No alignment, rescaling or windowing is applied. Each column of metrics is checked twice. The pooled value is the arithmetic mean of the 12 per-acquisition values. The individual limit applies to every acquisition independently.

| Error | Definition | Pooled ceiling | Individual ceiling |
|---|---|---:|---:|
| Attenuation | R(e[:,M]) | 0.0022 | 0.0027 |
| Edge | R of the concatenated flattened unit forward differences of e along columns and rows over both full slices, omitting the last column or row respectively | 0.0023 | 0.0029 |
| Section change | R((e[1]−e[0])[M]) | 0.00082 | 0.0011 |
| Drift | R(d−D) | 0.00061 | 0.00083 |
| Stripe | R(b−C) | 0.0185 | 0.036 |
| Projection | R(H(Z,d,b)−H(X,D,C)) over the complete noiseless detector grid | 0.010 | 0.0119 |

Reward is 1 only if the interface, all physical and operator checks, and all twelve ceilings pass. Equality at a ceiling passes. Any failure, runtime error or timeout scores zero. The one public smoke fixture checks return shapes and finiteness only, at reduced dimensions outside the graded range.
