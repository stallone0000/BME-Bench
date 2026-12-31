# Slice reconstruction contract

## Entry point

Implement the class method `networks.INR.fit_scan(raw, valid, m0, offsets, navigator, calibration, sigma)`. The verifier calls it by keyword in a CPU Python process, once per independent slice. Work only from that call's inputs. Treat them as read-only. No chronological or anatomical linkage exists between calls. All frames of a call are available together. There is no online horizon, temporal padding or inter-frame interpolation.

Modify `networks.py` and add importable helper modules as needed. The worker imports from `/workspace` using isolated Python 3. Keep `modules.py` and `interpolate.py` byte-identical. The scorer independently loads these two operators, then synthesizes all predictions from your returned arrays. An external executable or a volume on disk cannot substitute for the method. Do not inspect verifier files, other scans, process state or logs, alter the verifier or system installation, or use external data. Use deterministic computation within two CPU cores, 3 GiB total memory and 600 s for the whole verification including startup and scoring.

## Inputs and frames

All arrays are NumPy float64 except the Boolean mask. Shapes use acquisition index k, row r and column c in that order. H and W are each 40–52 on graded scans. Pixel centers have integer coordinates from (0,0) at top left, with positive directions down and right. Pixels represent 2 mm in both directions. Translations are in pixels. No rotation, slice mixing or change of resolution occurs.

| Argument | Meaning |
|---|---|
| raw (M,H,W) | Signed saturated signal in reference intensity units. No clipping. Invalid entries contain zero. |
| valid (M,H,W) | True if the corresponding detector sample was recorded. Measured exterior pixels are meaningful. Missingness may include entire strips. |
| m0 (H,W) | Exact unsaturated reference in [0,1.5]. The tissue mask B is m0 > 0. Background is zero. |
| offsets (M,) | Strictly increasing nominal ppm relative to scanner water. M is 21, 29 or 39. Subset of the dense grid below, including both endpoints and zero. |
| navigator (M,2) | Coarse per-frame translations (row, column). Each component is within 0.32 pixels of the true component. |
| calibration (3,2) | APT, NOE and MT rows in order. Columns are center relative to local water and full width at half maximum, both in ppm. Centers lie in [3,4], [−4,−3], [−1.5,−0.5], widths in [3,4], [4,5], [25,30] respectively. |
| sigma | Python float, standard deviation of independent additive Gaussian noise in raw units, positive and at most 0.012. |

Each k refers to the same frame in all arguments. The dense grid D has 97 distinct ppm values. Take all quarter-ppm multiples from −10 through +10 inclusive and both signs of 11, 12, 14, 17, 20, 25, 35 and 50, in increasing order. Held-out offsets U are the exact set difference D minus offsets.

## Required return value

Return a tuple `(tissue, poses)` of finite, real floating NumPy arrays. The scorer converts to float64. No squeezed axes.

* `tissue` has shape (H,W,6). All six channels must equal zero outside B. Within B channels 0 through 3 are dimensionless peak attenuation amplitudes for water, APT, NOE and MT, in [0.5,0.85], [0,0.15], [0,0.15] and [0,0.25] respectively. Their sum must be at most 1. Channel 4 is the residual local water shift in [−0.32,0.32] ppm. Channel 5 is water full width at half maximum in [1,2] ppm.
* `poses` has shape (M,2), in navigator order and units. Each component must be in [−1.8,1.8] and within 0.32 of its navigator value.

Interval endpoints are inclusive. The scorer allows absolute tolerance 1e-6 on inequalities, including the amplitude sum and rendered signal bounds. Exterior zeros and shapes are exact. No tolerance applies to metric ceilings. There are no rankings or tie breaks.

## Signal and acquisition conventions

The fixed `modules.spectrum` operator defines the normalized Z signal. Each pool contributes its peak amplitude divided by 1 plus the squared displacement in half widths. Z is one minus the sum of all contributions. A positive local shift moves **every** center toward more positive ppm. Water has relative center zero. All dense Z values must be finite in [0,1]. For rendering only, the scorer substitutes a unit water width outside B, where all amplitudes vanish. This makes background Z equal to 1. It has zero raw signal.

`modules.acquire` defines the clean scanner image. Multiply Z on the reference grid by m0 before sampling. Frame k at (r,c) observes this product at (r−poses[k,0], c−poses[k,1]) for the corresponding nominal offset. Sampling is bilinear with nearest border extension, no wrap. Integer coordinates sample exactly there. Thus positive motion moves tissue toward increasing indices. No gain normalization follows.

The phantom follows those same signal and sampling conventions. It contains smoothly varying field errors, heterogeneous tissue, focal contrasts and partial-volume transitions. Some frames have an additional signed ghost, a scaled circular row shift of the clean frame by an unknown integer number of rows with absolute gain at most 0.1. Only this artifact wraps. Independent noise follows, then invalid samples are zeroed. Neither the ghost parameters nor exact poses are supplied. The reconstruction target excludes noise and ghosts and includes signal behind missing data.

## Binary scoring

There are 12 acquisition regimes of three independent slices each. Each slice produces six errors. In every row compute 1000 times the square root of the arithmetic mean of squared scalar errors over the listed domain. The factor 1000 applies equally to all six rows. Use the submitted field and poses for predicted quantities, the latent phantom and true poses for targets. No spatial registration, rescaling or clipping is done after prediction.

| Error | Scalar error and domain | Pooled maximum | Maximum in each regime |
|---|---|---:|---:|
| Spectrum | Predicted minus true Z on B × U | 3.09 | 3.71 |
| Detail | Difference of Z errors at adjacent pixels over U, all horizontal and vertical in-mask pairs together | 3.70 | 4.41 |
| APT | Channel 1 error over B | 4.50 | 6.25 |
| NOE | Channel 2 error over B | 3.54 | 4.28 |
| MT | Channel 3 error over B | 3.84 | 5.06 |
| Acquisition | Predicted minus true clean scanner signal over all (k,r,c) where the true clean signal is strictly positive, including invalid detector entries | 2.41 | 2.98 |

For detail, use the neighbor at row +1 or column +1 minus the current pixel, without spacing normalization. Count each pair once, both endpoints in B, with no wrapping or padding. Each regime score is the arithmetic mean of its three slice errors per row. Pooled scores are arithmetic means of the twelve regime scores. Reward is 1.0 exactly when all calls and hard checks succeed and every pooled and regime score is at most its listed limit. Otherwise reward is 0.0.
