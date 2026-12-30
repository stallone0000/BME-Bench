# Calibration interface and acceptance criteria

## Scope

This is an offline engineering test on simulated B-mode transrectal prostate ultrasound sweeps. Each independent case contains a calibration sweep and a different unseen deployment sweep for the same scanner configuration. Calibration has no human labels. The frozen 2D image model is represented by simulated activations. All reported limits apply to this phantom system only.

Implement both entry points in place. The verifier takes a clean snapshot of the eight supplied Python files under `src`. Both files below must differ from the starter. The other six must be byte-identical. Keep regular files at their original paths. Additional files are ignored. Put helpers in the two editable files and use installed libraries only. The only calls into submitted code are through `src.pipeline.calibrate`. There is no command-line submission or separate model file.

* `src/utils/ultrasound_flow.py` provides `register(images) -> flow`.
* `src/train.py` provides `repair(images, teacher, restored, features, flow) -> soft`.

The first call gets its own image copy. The second gets the original calibration inputs and a copy of the returned flow. The verifier uses the returned flow from the first call and soft masks from the second. Both are evaluated independently as well as through adaptation. No in-place edits to inputs affect grading.

## Coordinates, time, and data

All arguments and results are finite native NumPy `float32` arrays. The grader supplies contiguous inputs. Index order is time, optional channel, row, column. Full calibration sweeps have `T = 12` frames, `H = 80` rows, and `W = 96` columns. Both entry points must also support arbitrary sequence lengths `T >= 2` (for example shorter causal prefixes during causality checks and `smoke.py`). Each pixel is `0.6 mm` square. The top-left pixel center is `(x, y) = (0, 0)`. Centers have integer coordinates with `x` increasing rightward and `y` downward. Every frame occupies the whole rectangular aperture with no invalid or padded pixels. Frames are consecutive at 25 Hz beginning at time zero. There is no wraparound, extrapolated time point, or link across sweeps. Each case starts from scratch.

| Array | Shape | Meaning |
|---|---|---|
| `images` | `T, H, W` | Log-compressed scalar B-mode brightness in `[0, 1]` |
| `teacher` | `T, H, W` | Frozen foreground logits at the original orientation |
| `restored` | `T, H, W` | Logits of the horizontally flipped view, returned to the original grid |
| `features` | `T, 12, H, W` | Signed unitless frozen output-head activations on that grid |
| `flow` | `T - 1, 2, H, W` | Finite displacements, each component in `[-24, 24]` pixels |
| `soft` | `T, H, W` | Corrected foreground probabilities in `[0, 1]`, including frame zero |

The outer pipeline receives flipped logits in flipped coordinates and reverses only the column index (`x` maps to `W - 1 - x`) before repair. Logits are natural log odds where positive values mean foreground. Pair `k` connects frame `k` to frame `k + 1`. The displacement is indexed on **frame `k + 1`**: a pixel `(x, y)` on frame `k + 1` samples frame `k` at `(x - flow[k, 0, y, x], y - flow[k, 1, y, x])`. Thus tissue moving right has positive first component. All scalar and feature pulls used by the engine and evaluator are bilinear with border replication and aligned corner centers (`align_corners=True`), as implemented in `src/utils/util.py`. Full-resolution flow is always in pixel units, never normalized coordinates.

## Strict causal streaming requirement

Calibration represents live intraoperative streaming at 25 Hz with **zero future lookahead**:

* For every `k` in `0, ..., T - 2`, `flow[k]` must depend **only** on `images[:k + 2]` (frames `0` through `k + 1`).
* For every `t` in `0, ..., T - 1`, `soft[t]` must depend **only** on `(images[:t + 1], teacher[:t + 1], restored[:t + 1], features[:t + 1], flow[:t])`.

The verifier audits causality directly across all 12 hidden regimes using both **future-frame perturbation** (replacing frames strictly after cutoff `c` with frames from another sweep) and **prefix truncation** (calling `calibrate` on the truncated prefix `[:c + 1]`). In every audit, `max |flow_full[:c] - flow_audit[:c]| <= 1e-5` and `max |soft_full[:c + 1] - soft_audit[:c + 1]| <= 1e-5` must hold.

## Signal model

The synthetic prostate cross-section spans tens of pixels and stays strictly inside the aperture as a single simply-connected region. Relative in-plane tissue motion between consecutive frames is diffeomorphic everywhere (no tearing) and combines global probe translation, rotation, anisotropic compression/expansion, broad axial flexure, **localized non-polynomial posterior probe-tip indentation with lateral bulging**, and **smooth differential shear/sliding across the exterior periprostatic fascia** outside the gland. Motions can exceed a speckle cell between frames.

During a sweep the probe also translates continuously in elevation through a 3D scattering volume:

* Complex scattering speckle evolves continuously along elevation so adjacent frames retain substantial speckle correlation while frames separated by several steps decorrelate substantially.
* The true gland cross-section in undeformed material coordinates evolves smoothly over time in area, centroid, and contour shape, and may exhibit **local concavities** (such as a posterior median-sulcus / bilobar indentation) rather than remaining a static or strictly convex/star-shaped cross-section.

Image brightness is not conserved. Gain drift, depth attenuation, **abrupt mid-sweep acoustic-coupling/gain regime shifts**, moving deep acoustic shadows, **probe-stationary near-field reverberation and ring-down clutter anchored in sensor coordinates `(x, y)`**, electronic noise, and clipping affect the B-mode image. The gland parenchyma tends to be hypoechoic (darker) relative to periprostatic surroundings. The true capsule produces a narrow bright return near the zero level `Z = 0`. There may be a second, locally stronger, approximately parallel exterior reverberation return several pixels **outside** the gland (`Z < 0`), without the dark-to-bright parenchymal transition of the true capsule.

The ideal logit `Z` is the **signed Euclidean distance in undeformed material pixels** to the instantaneous evolving 3D gland cross-section boundary, positive inside and negative outside, transported to image coordinates by the frame's material deformation map. True occupancy is `Z > 0` and the ideal soft probability is `sigmoid(Z)`, including `0.5` at `Z = 0`.

The two observed views (`teacher` and `restored`) carry substantial scanner error relative to `Z`, combining persistent spatial bias, smooth frame-dependent drift, abrupt mid-sweep jumps, **local acoustic-envelope-gated bias** (dependent on local B-mode brightness/shadowing), and smaller spatially correlated decoder noise. In addition, directional flip-asymmetric error modes appear with opposite sign/scaling between `teacher` and `restored`. Across both calibration and deployment sweeps, the systematic error of `teacher` relative to `Z` is representable by the single-frame 24-channel acoustic-gated residual head defined in `src/engine.py` (concatenating `features` and `acoustic_gate(images) * features`), with small activation noise and **no fixed channel semantics across cases**. The unseen deployment sweep changes anatomy, 3D elevation trajectory, speckle, motion, shadows, and shift timing while preserving the scanner's response basis and calibration coefficients. Neither view supplies ground truth.

## End-to-end scoring

The shipped `src/engine.py`, `src/utils/util.py`, and `src/utils/losses.py` are normative executable definitions of the fixed `float32` adaptation and deployment operators:

* `acoustic_gate(images)` applies a single-frame `17 x 17` replicate-padded box average `env` and returns `tanh((env - 0.35) / 0.18)`.
* `expand_features(images, features)` concatenates `features` and `acoustic_gate(images)[:, None] * features` into 24 channels.
* `adapt(images, teacher, restored, features, flow, target)` starts from zero 24-channel weights `w` for every case, builds a curvature-weighted preconditioner from detached `target`, and runs 10 updates over all 11 adjacent calibration pairs minimizing the weighted sum of `BCEDiceLoss`, soft-target BCE, temperature-scaled knowledge distillation, residual-weighted temporal consistency, and dual-scale foreground/background prototype cosine alignment.
* On the unseen 10-frame deployment sweep, `deploy(images, teacher, features, w)` evaluates `teacher + einsum("tchw,c->thw", expand_features(images, features), w)` independently on each single frame with zero temporal context, no flipped view, and no optical flow.

Let `L` be the deployed logit, `P = sigmoid(L)`, `E = P - sigmoid(Z)`, `M = (L > 0)`, and `G = (Z > 0)`. All band comparisons include equality (`>=`, `<=`) and use the true `Z` in that frame. Any spatial pull in an evaluation metric uses the **true** current-grid motion and `src/utils/util.py:warp_image_with_flow`. All finite-difference displacement gradients `(u_x, u_y, v_x, v_y)` use unit-spacing centered differences in the interior and first-order one-sided differences on outer edges and corners (`np.gradient(flow, axis=(2, 3))`).

Each case produces six minimized error metrics. Within a case, each mean or quantile pools all specified pixels across the listed frames.

| Error | Definition | Pooled ceiling | Every-regime ceiling |
|---|---|---:|---:|
| Motion | Mean Euclidean norm `||flow - true_flow||_2` in pixels at calibration pixels with `Z >= -5`, frames `1` to `11` | `0.151` | `0.190` |
| Strain | Mean Frobenius norm `sqrt((u_x - u*_x)^2 + (u_y - u*_y)^2 + (v_x - v*_x)^2 + (v_y - v*_y)^2)` at calibration pixels with `Z >= -5`, frames `1` to `11` | `0.0195` | `0.0294` |
| Supervision | Mean `|soft - sigmoid(Z)|` on `-3 <= Z <= 3` over all calibration frames `0` to `11` | `0.0390` | `0.0510` |
| Overlap | Arithmetic mean over deployment frames `0` to `9` of `|M XOR G| / (|M| + |G|)` | `0.0158` | `0.0216` |
| Flicker | Mean `|E[t] - pull(E[t - 1], true_flow[t - 1])|` on `-3 <= Z <= 3` in current deployment frames `1` to `9` | `0.0430` | `0.0520` |
| Tail | Sorted ascending `|E|` on `-3 <= Z <= 3` over all deployment frames `0` to `9`, zero-based element `ceil(0.95 * (N - 1))` among `N` values | `0.152` | `0.202` |

The true foreground `G` is nonempty and simply connected in every frame. The grader computes tensor warps and array operations in `float32`, probabilities via `scipy.special.expit`, count ratios and case/regime aggregations in `float64`, with no score rounding or hidden tolerance. There are `12` hidden clinical regimes with `8` independent cases each (`96` cases total). Each regime score is the arithmetic mean of its `8` cases; the pooled score is the arithmetic mean of the `12` regime scores. Every ceiling in both columns is an inclusive upper bound.

All of the following hard physical, topological, and causal barriers must also hold for **every** case:

* **Diffeomorphic conservation**: At every pixel of every calibration pair, the Jacobian determinant `(1 - u_x)(1 - v_y) - u_y v_x` of the backward coordinate map `(x - u, y - v)` must lie in `[0.55, 1.55]`.
* **Topological Betti invariance**: In every deployment frame `0` to `9`, the 4-connected foreground mask `M = (L > 0)` must have `beta_0 = 1` (exactly one 4-connected foreground component) and `beta_1 = 0` (zero enclosed holes: every 4-connected component of `~M` must touch the outer image border).
* **Volume conservation and worst-frame overlap**: In every deployment frame, `||M| / |G| - 1| <= 0.10` and single-frame overlap error `|M XOR G| / (|M| + |G|) <= 0.065`.
* **Causality, interface, and finiteness**: Both returns must satisfy dtype, shape, range, finiteness, and strict causality audits across all 12 regimes. All derived metrics must be finite. Any failure, exception, or timeout yields reward `0.0`; passing all checks yields `1.0`.

## Execution

The CPU verifier runs offline with `2` CPUs and a `600` second total timeout. Stay below `3 GiB` total RSS including the grader. A single isolated unprivileged Python worker imports the snapshot with one thread per numeric library and random seeds initialized to zero. Keep calls deterministic and independent across cases. Use only the supplied arrays and installed libraries. Do not access external data, inspect the grader, modify fixed modules, spawn subprocesses, communicate across cases, or write to the worker's binary output stream. The smoke script checks interface shapes and types only; it is not graded.
