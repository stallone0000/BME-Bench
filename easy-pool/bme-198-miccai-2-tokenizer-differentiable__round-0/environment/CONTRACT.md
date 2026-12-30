# Compact CT memory

## Integration

All graded calls use Python 3 and CPU PyTorch. Work in `/workspace`. Replace the implementations below the line `# === Extension point ===` in both `codec/svr.py` and `codec/tta.py`. Preserve that line and all preceding bytes. Keep `codec/__init__.py`, `codec/reader.py` and `codec/rma.py` unchanged. You can import new Python helpers from the same package. The verifier loads the fixed operators independently and uses them for scoring. No command-line entry point or saved predictions are read.

Both functions take and return finite, dense, CPU `torch.float64` tensors, apart from the integer slot count. Preserve the inputs. Work deterministically from the arguments of each call, without persistent state between scans. Use at most two CPU threads and 3 GiB of memory including the verifier. The complete verifier has 600 seconds for all twelve scans. No accelerator, network access, external weights, training corpus or additional installation is needed. Do not inspect test files, alter the runtime or interfere with the verifier. This is an offline engineering test on synthetic CT data.

## Scan conventions

One study per call. The acquisition lattice is `[T,H,W]` with indices starting at zero in slice, row, column order. Positive x points to patient left, y posterior and z superior. The first and last voxel centres on each axis have normalized coordinates −1 and +1. The physical origin is the midpoint of the field of view. Spacing is in mm in array order. The image covers 260 mm across columns and 220 mm across rows between extreme centres. Slice spacing lies in [1,5] mm. The complete study is available together. There is no clock, causal restriction or inter-study alignment.

The provided `reader.patches` defines the encoder output. You receive that output directly. Input attenuation is in HU. Each voxel has eight channels in this order

1. normalized x, y and z
2. attenuation clipped to [−1000,1500] and divided by 1000
3. four windows evaluated on the original HU, with (centre, width) equal to (−550,900), (50,340), (400,1400), (100,140) in HU. Each maps the interval from centre minus half width through centre plus half width linearly to [0,1] and saturates outside.

Each slice uses nonoverlapping 4 by 4 voxel means starting at the upper left. Both dimensions are multiples of four. No padding, discarded cells or partial volumes outside the image. Within a slice, index `n` advances across patch columns first, then patch rows. The frozen contextualizer in `reader.py` operates on these flattened indices and on corresponding patch indices across slices. Its relative offsets are key minus query, with no wrap, mask or extra boundary tokens. Index order stays fixed even at row transitions. The final descriptor combines the original patch with context as implemented in that file. All targets use these final descriptors.

## Compression interface

`codec.svr.calibrate(x, questions, gates, slots) -> (field, masses)`

* `x` has shape [1,T,N,8] with 6 ≤ T ≤ 32 and 4 ≤ H/4,W/4 ≤ 12. N is (H/4)(W/4). L = T N. Flat index i = t N + n.
* `questions` has shape [M,4], 1 ≤ M ≤ 128. Each row is an embedded question in normalized x, y, z and scaled attenuation coordinates, with components in [−5,5]. Rows are independent reads of one memory. There are no masks, padding, labels or special rows.
* `gates` has shape [M,3]. Positive fractions sum to one per question, in fine, pair, quartet order. They describe the required scale mix before evidence weighting.
* `slots` is 24. Return one shared field [24,L] in [−60,60] and one vector of mass logits [42] in [−20,20]. Both are dimensionless. No gradients through calibration are required.

The representation is defined by the fixed `reader.pack(x, field, masses, gates)`. Each field row supplies the selection logits for one slot over every patch, with unit temperature. The 24 resulting descriptors occupy positions 0 through 23. Positions 24 through 35 are means over consecutive disjoint pairs of these slots, positions 36 through 41 means over consecutive disjoint quartets of the original slots. Both partitions begin at slot zero. All eight descriptor channels share the same weights. Mass logits are normalized separately within those three blocks. Each question assigns its prescribed gate fraction to each block, distributed according to that block's normalized masses. Equal logits receive equal weight. There is no sorting or tie break. Only the packed descriptors and priors reach the second interface.

## Differentiable readout

`codec.tta.response(values, questions, prior) -> (z, y, j)`

* `values` is [1,42,8] and `prior` is [M,42] from `reader.pack`. Questions are the same [M,4] tensor. Return a tuple of three tensors in question order.
* The first two outputs are defined by the first two results of `reader.read(values, questions, prior)`. The [M] vector z is the natural log of the prior-weighted sum of exponentials of question/descriptor dot products over the first four channels. There is no additional temperature. The [M,8] matrix y is the corresponding normalized read of all eight channels.
* The [M,8,4] tensor j contains the partial derivative of y[m,c] with respect to questions[m,d] at [m,c,d]. Hold values and prior fixed here. No cross-row derivatives are requested.
* The entire tuple must support reverse differentiation including through j. For verification x, questions, gates, field and masses become independent gradient leaves after calibration. The graph continues through the fixed pack operation into your response. The verifier compares all three outputs and the five gradients of a scalar contraction of those outputs with fixed standard normal cotangents against independent differentiation of the fixed reader. Gates vary as independent entries for this check, with no renormalization. No perturbation of a question triggers recalibration or changes its gate. Each checked element must have absolute error ≤ 2e−9 + 2e−8 times the absolute reference value. Missing gradients, nonfinite data or a wrong type or shape fail.

## Quality limits

For each scan the dense target is the same readout and query derivative on `x.reshape(1,L,8)` with uniform prior 1/L. The verifier computes the compact response from your field and masses using the fixed operators. For each group below, subtract the dense target from that compact result. Scan error is the square root of the unweighted mean of squared differences over all listed elements, including all questions. Pooled error is the arithmetic mean of the twelve scan errors, with equal scan weights. Worst error is the maximum scan error. All limits are inclusive and comparisons use unrounded values.

| Error group | Elements per scan | Pooled limit | Worst limit |
|---|---|---:|---:|
| Log evidence | z, M | 0.00585 | 0.00685 |
| Location | first three columns of y, 3M | 0.00730 | 0.00803 |
| Attenuation and windows | remaining five columns of y, 5M | 0.00494 | 0.00580 |
| Query sensitivity | all of j, 32M | 0.00645 | 0.00728 |

All errors are in the scaled units above. A score of 1 requires every interface, numerical and gradient check and all eight limits. All other outcomes score 0. The public smoke example checks only the interface. Its size and values convey no grading distribution.
