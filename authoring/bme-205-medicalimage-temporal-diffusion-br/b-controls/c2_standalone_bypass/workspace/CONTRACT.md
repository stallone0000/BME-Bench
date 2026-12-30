# Dynamic angiography calibration

## Submission surface

Work in /workspace. All inputs are in memory. Python 3, NumPy, SciPy and OpenCV are available. Extend both Python modules below their respective `# === extension ===` lines. Everything up to and including each marker is protected byte for byte. Keep the existing symbols above it intact at runtime. You can import additional local modules. Only the installed stack and your workspace are available to your algorithm. No network, other processes, test introspection, saved answers or changes to the evaluator. Use deterministic calculations and at most two CPU threads. Budget 600 seconds for the entire suite including generation and scoring. Peak resident memory in the verifier process including study data must be at most 3 GiB.

The evaluator calls `inference.predict_sequence(case)` for each case in one Python worker. A case can be repeated. The maximum absolute difference between repeated state entries must be at most 1e-9. Each case is independent. Your `inference.estimate(case, fit)` must use the supplied callable for the transport estimation on every case. It is your `bolus_simulation.fit`, with arguments and intermediate return type of your choice. A never-called fit fails. Do not cache a reference to it at import time. Leave inputs unchanged. Return a tuple of three finite NumPy float64 arrays `(q, warp, shift)`. The supplied wrapper appends the reconstructed background, density and node concentrations in that order. Each appended array must be finite float64 and match the protected render within 1e-9 maximum absolute error. Protected forward operators must agree with the original to within 1e-12 maximum absolute error. Scoring always rebuilds those three arrays from the returned physical state with protected code. There is no separate image submission.

## Acquisition

A case is a dictionary of NumPy arrays. Integers use native signed int64 and reals use float64. Indices are zero-based. Graded studies have T=24 frames, H=W=80 pixels, N=106 nodes and G=15 contiguous branch IDs. The smaller constant-image smoke case must also return valid state and arrays. Its reconstruction quality is unscored.

| Key | Shape | Meaning |
|---|---|---|
| ref | H,W | clean contrast-free radiograph in detector gray levels [0,255] |
| cine | T,H,W | contrast-filled exposures in [0,255], no rounding |
| time | T | strictly increasing exposure centers in seconds relative to the acquisition trigger |
| phase | T,2 | synchronized respiratory and cardiac phase in radians, in that order |
| sigma | scalar | nominal independent detector noise SD in gray levels at gray 128 |
| tree | N,4 | node centers x,y,z and diameter, all in mm |
| parent | N-1 | parent node of each non-root node in order 1 through N-1 |
| group | N-1 | branch ID of each incoming edge, same order |
| cal | 3 | positive shape exponent, velocity scale in inverse seconds, nonnegative dispersion gain |
| pixel, node, value | each L | sparse radiographic response entries, pixel and node are integer indices, value is integrated thickness in mm |

The entire sequence is available, including later frames. No streaming constraint, temporal wrap, temporal padding or synthetic endpoint samples apply. Exposure duration is negligible. The trigger may precede or follow the first frame. Phase offsets are arbitrary but consistent within a case. Time and phase samples correspond to the same frame index. No interleaving or delayed channels.

Tree coordinates refer to a 1 mm isotropic grid with centers at integer coordinates from the origin, x right, y down, z along the projection rays. All parent IDs precede their children, and node 0 is the inlet. Edge lengths are Euclidean between centers. The calibrated response already includes the rasterizer's origin offset, projected overlap, voxel ownership at junctions, aperture and point spread. It is authoritative even for invisible nodes. Row index is row times W plus column, node index addresses the corresponding concentration, and duplicate contributions add. Blank entries contribute zero. The response is defined before vessel motion. Detector sample centers are at integer (row,column), (0,0) top left. Both axes have 1 mm pitch.

## Physical state and reference fields

The forward behavior of `propagate`, `fields`, `response`, `render` and their dependencies in the protected modules defines the calibration, including numeric floors. All state bounds below are inclusive.

* `q` has shape (G+3,). The first G entries are dimensionless branch velocity multipliers in [0.4,2]. The final three are inlet arrival in seconds relative to trigger in [-0.03,0.23], inlet time constant in seconds in [0.055,0.21], and detector gain in gray levels per mm in [5,16]. Caliber means the child diameter. Each path inherits all upstream transit delays. Dispersion uses elapsed travel from the inlet, excluding the time offset. The peak normalization is shared over all nodes and continuous time, including unobserved peaks. Tied maxima give the same scalar. Arrival is inclusive with the supplied small positive time floor. Every child arrival must strictly follow its parent. The node concentration U has shape (T,N) and must lie in [0,1] with 1e-10 upper roundoff allowance.
* `warp` has shape (T,2,5) with entries in [-5,5] pixels. These are backward displacements sampling ref for each output pixel, added in row then column order. Both rows use the five basis images in `fields` in their supplied order. The normalized horizontal and vertical coordinates run from -1 to 1 inclusive at outermost centers. Sample bilinearly with nearest-edge extension. The result B is clean aligned anatomy, with no injected contrast, noise, transient hardware or scatter.
* `shift` has shape (T,2) with entries in [-6,6] pixels. These are independent forward displacements of the projected vessel layer in row then column order. Positive means down or right. Bilinear sampling uses the inverse offset with every out-of-frame lattice value zero, including for fractional interpolation at the edge. The anatomy warp does not act on this layer. Clean contrast subtracts gain times shifted thickness from B. The reported density V is twice this positive gray deficit clipped to [0,255], before corruption. Both B and V have shape (T,H,W) and must be in [0,255]. No integer conversion, individual frame scaling or display inversion.

## Variation and nuisance terms

The input is synthetic. It uses branching centerlines with taper, asymmetric daughters, possible focal narrowing, overlapping projections and a range of injection speeds and dispersions. Typical branch factors are near one, with substantial deviations. The reference can contain bone, texture and stationary instrumentation. Anatomy translation follows the respiratory fundamental, with other warp components dominated by its second harmonic. Projected vessel translation contains both respiratory and cardiac fundamentals. Every motion component can have its own constant registration offset. Amplitudes and phase offsets vary by component. The nontranslation anatomy terms can also contain the respiratory fundamental. Frame jitter has a typical scale of a few hundredths to a tenth of a pixel and the vessel layer can move abruptly for short intervals independent of phase. No registration at a particular frame, dark-free interval or visible peak is guaranteed.

The noiseless enhanced image is contaminated by smooth spatiotemporally correlated scatter of either sign and superposed moving dark linear device shadows that can cross the vessel tree. Their orientation is unrestricted. A shadow can curve gently, taper at an endpoint inside the field of view or cross the whole detector. Its approximately Gaussian cross section has a standard deviation of order one pixel perpendicular to the local centerline. Width and depth can differ between devices. They are absent from both targets. Finally, independent zero-mean Gaussian noise has local SD `sigma * (128 / clip(I,96,255))**0.85`, where I is gray level after these disturbances and before final clipping to [0,255]. The disturbance realizations and device geometry are unknown. No correction to the supplied measurements is prescribed.

## Binary acceptance

All structural requirements and physical limits apply on every case. There are 12 hidden regimes with five independent studies each. Compute these five errors per study, then take the arithmetic mean over studies within each regime. For each axis the pooled score is the arithmetic mean of those 12 means. The worst score is the largest of the 12 means on that axis. Ties use the first regime in evaluation order for reporting and leave the score unchanged. Every pooled and worst score must be at or below its ceiling. Comparisons use unrounded float64 values. Any failure gives 0.0, otherwise 1.0.

Use lower-case letters for hidden truth and upper-case for reconstruction. Define `R(X,x) = sqrt(sum((X-x)**2) / max(sum(x**2),1e-12))`. Sums and means cover all specified samples, including zeros. D takes later minus earlier at each consecutive pair of frames in the original detector grid, without time division or wrap. L includes all nodes that never occur in parent, including ones without direct detector response.

| Error | Per-study definition | Pooled ceiling | Worst ceiling |
|---|---|---:|---:|
| Anatomy RMSE in gray levels | `sqrt(mean((B-b)**2))` | 0.08 | 0.1164 |
| Vessel density | `R(V,v)` | 0.014 | 0.018 |
| Temporal change | `R(D(V),D(v))` | 0.0378 | 0.0494 |
| Distal enhancement | `R(U[:,L],u[:,L])` | 0.0258 | 0.0398 |
| Mask Dice loss | `count(M XOR m) / max(count(M)+count(m),1)` | 0.0084 | 0.0112 |

M and m are strict tests V > 20 and v > 20 over the whole cine. Equality is background. Count means number of true entries. Two empty masks have zero loss.

For floating-point comparisons each returned state entry must itself be in range with no rounding or tolerance. A row with equal-valued or absent sparse responses requires no special ordering. No peak-frame selection, nearest-node assignment or mask postprocessing is part of evaluation.
