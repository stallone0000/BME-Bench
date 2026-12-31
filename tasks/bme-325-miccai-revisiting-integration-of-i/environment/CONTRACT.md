# Four-phase liver MR series recovery

## Scope and interface

Recover the precontrast, arterial, portal venous and late acquisitions (phase IDs 0, 1, 2, 3 in that order). These are synthetic research exams. Do not change any image sample or replace a missing field. Each output stack must contain exactly one original frame per station. No frame can enter two stacks.

Edit the code **below** the extension boundary in each of `dictionary.py` and `fusion.py`. Keep the marker and all preceding bytes intact. Implement both instance methods at their existing indentation. Extra helper modules under /workspace are allowed. Leave the other supplied files unchanged. Python 3 runs with /workspace on the import path. There are no command line submissions. The installed `scanner.recover` calls

1. `model.header.evidence(pixels, tags, frame_logits)` returning `(trust, context)`.
2. `model.joint.assemble(pixels, tags, frame_logits, trust, context)` returning `assignment`.

Context is an arbitrary in-memory object shared between those two calls. Inputs are read-only by contract. Use deterministic CPU inference within two cores and 3 GiB total memory including grading. No downloads, CUDA, file-based communication, persistent state across calls, grader access or modifications to frozen code or weights. The complete verifier has 600 seconds. Work on each exam independently using all its stations, including both endpoints. There is no causal cutoff. Calls use a batch of B exams with S positions each. B is 384 for grading and 1 for smoke. S is 9 to 12 inclusive. There is no padding or wraparound.

All axes are zero based. Inputs are NumPy float32 arrays.

* `pixels[B,S,4,5,5,5]` indexes exam, station, candidate frame, tissue, row, column. The tissue patches in order are paraspinal muscle, aorta, portal vein, liver parenchyma and spleen. These are registered regional magnitude samples, unsigned scanner units rounded and saturated to [0,65535]. Centers correspond anatomically within an exam. Rows increase posteriorly and columns to patient left, from pixel (0,0) in the anterior right corner. Pixel pitch is 1.5 mm. Stations ascend inferior to superior, starting at relative z = 0 mm with 3 mm pitch. No interpolation, crop or extra sampling is performed by the grader.
* `tags[B,S,4,3]` uses the same candidate axis. Three already decoded header channels represent bolus-relative acquisition time, temporal position and protocol phase cue. Units are nominal phase indices for all three. The first and last are continuous, the middle integer-valued. Zero is observed precontrast evidence. NaN alone denotes missingness. Values outside [0,3] are possible and are not clipped. There is no absolute clock or midnight rollover to infer.
* `frame_logits[B,S,4,4]` are unnormalized phase scores, last axis in phase order, from the frozen readout run on that frame alone with its observed tags. They use the same observations and can be overconfident. The calibrated model was trained on synthetic singletons and short, correctly ordered series with different noise and header failure distributions. No retraining occurs during grading.

## Acquisition envelope

Each station contains a fresh permutation of all four phases. The same exam shares anatomy, scanner characteristics and contrast kinetics. There is no patient overlap between exams. Magnitudes approximate a T1-weighted spoiled gradient echo with 4 ms repetition time and flip angles around 10–16 degrees. Reference log signal ratios to muscle, before vascular partial-volume effects, are approximate population landmarks, not exact bounds.

| Phase | Aorta | Portal vein | Liver | Spleen |
|---|---:|---:|---:|---:|
| Pre | -0.06 | -0.06 | 0.30 | 0.22 |
| Arterial | 1.34 | 0.41 | 0.44 | 0.94 |
| Portal | 0.81 | 1.05 | 0.64 | 0.78 |
| Late | 0.49 | 0.58 | 0.54 | 0.55 |

Contrast strength, delayed wash-in, vascular mixing with parenchyma and baseline relaxation vary. Log magnitudes have common anatomic trends, acquisition-specific gain and smooth spatial drift, plus local fluctuations of order 0.1–0.2. Fine structure can persist through adjacent sections of a single breath hold. Different acquisitions have residual misregistration. Complex noise precedes magnitude formation. Respiratory artifacts include localized attenuation and row streaks. The relative reliability of these effects varies.

A copied header block originates from one other phase in that exam. All observed fields on the frame share the same source. Copy errors often persist over contiguous stations of the affected acquisition. Most blocks are authentic, with roughly a quarter misassigned overall. Given source phase, values scatter around its index with typical standard deviations about 0.6, 0.25 (before rounding) and 0.7 respectively. The time channel can share a small exam-wide offset. An authentic block may disagree with the image and a copied one may happen to agree. Fields may be absent individually or for whole positions. A missing block carries no vote.

## Output and safety checks

Return floating NumPy arrays. Values must be finite probabilities in [0,1] with absolute roundoff tolerance 0.000001. No clipping or normalization by the evaluator.

* `trust[B,S,4]` indexes candidate frames. A score of 1 means retain, 0 means reject. An entirely absent header must receive exactly zero. Trust is graded separately on copied and authentic observed blocks. Retain the entire block at trust **at least** 0.5. Otherwise remove all its fields. Never fabricate a value.
* `assignment[B,S,4,4]` indexes **phase then candidate** at each station. Every row and column must sum to one within absolute tolerance 0.00001. The hard decision at that station is the permutation of candidate indices maximizing the sum of the four selected entries, one per phase. For an exact tie take the lexicographically smallest candidate tuple in phase order. Sums use float64 dot products with flattened permutation matrices in row-major order.

The worker converts outputs to little-endian float64. Any interface, integrity, range, conservation or missing-header failure, process error or timeout fails the whole submission.

## Losses

All five are errors, lower is better. A scoring block comprises B exams. For exam b, station s and phase p, let G[b,s,p] be the true candidate and D the hard decision. Let A denote assignment, H denote trust and Y be the one-hot encoding of G on the candidate axis. Means below are arithmetic.

1. **Routing** is the mean over exams of the square root of the mean over stations and phases of the sum over candidates of (A − Y)².
2. **Broken exams** is the fraction of exams with D different from G for at least one station and phase.
3. **False retention** is the square root of mean H² over copied blocks having any observed field.
4. **False rejection** is the square root of mean (1 − H)² over authentic blocks having any observed field. Both header subsets are nonempty in every scoring block.
5. **Readout drift** measures the effect on the calibrated series model. Form four stacks per exam from D in ascending station order, with rejected headers set to all NaN. Reference stacks use G and remove exactly the copied headers, keeping original missing entries and noisy pixels. For each stack, concatenate the 16 pooled features returned by `scanner.load()(pixels, tags)` with the four returned phase logits divided by four. Take the root mean square difference of the two 20-vectors, then average over exams and phases. The grader uses the supplied evaluation-mode float32 model, all stacks in exam-major then phase order, and float64 differences.

## Pass condition

Each of 12 regimes has two independent scoring blocks. Average the two loss vectors with equal weights. Average those 12 vectors equally to obtain the pooled losses. Every unrounded value must be at or below its applicable limit, including **each** regime individually. Regime IDs here start at zero. They are evaluation strata, never model inputs.

| Scope | Routing | Broken exams | False retention | False rejection | Readout drift |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.0468 | 0.107 | 0.244 | 0.164 | 0.0172 |
| Each of 0, 1, 2, 3, 5, 6, 7, 8, 10 | 0.053 | 0.126 | 0.273 | 0.220 | 0.027 |
| 4 | 0.095 | 0.230 | 0.273 | 0.220 | 0.027 |
| Each of 9, 11 | 0.120 | 0.272 | 0.300 | 0.220 | 0.030 |

Reward is 1.0 only when every check passes, otherwise 0.0.
