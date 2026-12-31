# Sparse 3D annotations to normalized dose

## Domain

Each input is an independent, static, co-registered Cartesian CT crop. The full volume is available at once. There is no temporal state, setup transform or missing slice. Arrays use (z,y,x), with x fastest in C order, voxel centres at index times spacing in mm and the first centre at (0,0,0). Positive coordinates follow increasing indices. Only distances within the crop matter. The dose unit is one target prescription.

Scored crops have shape S = (16,36,36) with spacing (2.4–3.3,2,2) mm. The code must also accept the smaller smoke example. Real-valued volumes are NumPy float32. Each case includes

* `ct` of shape S in HU. The phantoms contain a compact, possibly lobulated, enhancing target T and a narrower, curved tubular organ O traversing the slice stack. Both have interior strokes. They may abut, with disjoint voxel membership. In local soft tissue the target has positive contrast and the organ negative contrast, typically tens of HU before acquisition. Shape, offset, contrast, blur, correlated texture, bias, noise, artifacts and other structures vary. Other tissue can have similar contrast. The background B is everything outside both structures, including high contrast tissue.
* `marks` of shape S, uint8. Values 1, 2 and 3 mean certain target, organ and background respectively. Zero is unknown. Strokes run within individual axial slices. An unmarked slice gives no evidence of absence. Every class has at least one marked voxel.
* `spacing`, a tuple of three positive floats, in array order.
* A CT-derived oversegmentation, passed to the predictor as integer cell IDs. Only its soft edge map `boundary` of shape S is available to the extensions. Cell boundaries need not be anatomical boundaries.

## Editable code and calls

Preserve `engine.py`, `boundary.py` and all bytes through the line `# Editable extension` in each model file. Edit below those lines. Additional local helper modules are allowed. The verifier imports the functions in one persistent Python 3 worker in /workspace. The fixed engine and scoring run separately. Respond only through return values. No external files, network, subprocesses, case lookup, test access, grader changes, or dependencies on other cases. Use CPU and at most two threads, with a total working set below 3 GiB including the verifier. The verifier has 600 seconds for 192 cases including startup and scoring. The worker runs under torch.no_grad with deterministic PyTorch algorithms and resets NumPy legacy and torch seeds to zero before encode. Seed any other generators yourself.

Every return array must be a plain, finite NumPy float32 ndarray in the inclusive bounds below. All three calls use aligned copies of the input arrays. Channels precede spatial axes. Class channel order is T, O, B.

1. `prototype.encode(ct, marks, spacing, boundary)` returns voxel features of shape (C,*S), integer 2 ≤ C ≤ 32, in [-100,100].
2. `prototype.refine(ct, marks, spacing, boundary, logits, edge)` returns additive logit corrections of shape (3,*S) in [-4,4]. Here `logits` are the fixed head's uncorrected scores of shape (3,*S), and `edge` is a normalized edge response of shape S.
3. `guidance.decode(ct, marks, spacing, probabilities)` returns a pair (fine, wide) of scalar activation volumes in [0,1], shapes S and S/2 respectively, without batch or channel axes. The input probabilities of shape (3,*S) are final, after correction and channel softmax.

## Fixed interpretation

`engine.predict` and the frozen source define the numerical operators. The cell map undergoes the three supplied 3D Sobel correlations with zero padding by one voxel, nonzero gradient magnitude detection, then normalized 3×3×3 Gaussian smoothing (sigma 0.8 voxel, zero padding). The prototype head uses an identity projection, channel normalization, per-class means over all marked features in this single case, unit normalization of those means and temperature 0.25. Normalization uses PyTorch's default epsilon 1e-12. The edge input uses the same Sobel filters on the uncorrected softmax target minus organ probability, square root of summed squared responses plus 1e-6 inside the root, divided by the volume maximum of that root plus 1e-6.

The corrected scores give probabilities p. Both scales undergo the fixed multiplicative gain in `Guidance.forward` with raw parameters 1.5 and 2.0. The gain is resized to each scale before multiplication. The gated wide field is then upsampled to S. All resizing uses trilinear interpolation with endpoints aligned, so index i of an output axis of length m samples i(n−1)/(m−1) on the input axis of length n. Dose d is the sum of the two resulting fields after isotropic Gaussian spread and weighting. The (width in mm, weight) pairs are (1.85,0.52) and (3.6,0.45) for fine and wide. SciPy gaussian_filter uses sigma = width/spacing, truncation 3, radius floor(3 sigma + 0.5) per axis, zero exterior and no rescaling at the border. No dose rescaling or masking follows. This fixed surrogate represents spatial spread in a prediction head. It does not model a treatment machine.

## Acceptance

All comparisons are inclusive except the strict mean-dose ordering. Evaluate scores in float64 from the engine outputs with no tolerance or rounding. Let Dq be the (100−q)th percentile of dose inside T only, via NumPy linear interpolation on ascending values at zero-based fractional index (|T|−1)(100−q)/100. Averages and RMS use equal voxel weights within their named sets. Write [a]+ for max(0,a).

For **every case** the highest probability class at each stroke must match its mark (first channel wins ties). The maximum dose anywhere must be ≤ 1.30, the O mean ≤ 0.125, D95 ≥ 0.745, and mean dose in T strictly above that in O. All are benchmark constraints.

Compute five costs per case. Sums without an indicated region use the whole crop. The tail contains exactly ceil(0.1 |O|) highest-dose organ voxels, with equal values interchangeable.

| Cost | Definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Structure | Mean over k = T,O of 1 − 2 sum over k voxels of p_k / (sum p_k + voxel count of k) | 0.073 | 0.101 |
| Cold target | 0.5 RMS in T of [1−d]+ plus 0.5 [1−D95]+ | 0.035 | 0.051 |
| Hot and nonuniform target | RMS in T of [d−1]+ plus 0.1 (D2−D98)/(D50+1e−8) | 0.0318 | 0.038 |
| Organ exposure | 0.5 mean dose in O plus 0.5 mean dose in the tail | 0.151 | 0.248 |
| Spill | Sum of d² over B divided by the voxel count of T | 0.67 | 0.725 |

There are 12 hidden regimes with 16 cases each. Take arithmetic means within each regime, then the unweighted mean of those 12 vectors. Reward is 1 only for valid execution, all case constraints, all five pooled ceilings and all five ceilings in every regime. Otherwise reward is 0. The single smoke example checks only the interface.
